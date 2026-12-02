#include "vcsr_tc.hpp"

#include "kernel.cuh"
#include "pack.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vcsr_tc {

namespace {

void check_cuda(cudaError_t err) {
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

TileShape resolve_tile_shape(TileShape req, int m, int width) {
  if (req != TileShape::Auto) return req;
  if (m <= 128) return TileShape::BM16_BN64;
  if (m <= 512 && width <= 2048) return TileShape::BM32_BN128;
  return TileShape::BM64_BN128;
}

int tile_bm_bundles(TileShape tile) {
  switch (tile) {
    case TileShape::BM64_BN128:
      return 4;
    case TileShape::BM32_BN128:
    case TileShape::BM32_BN64:
      return 2;
    case TileShape::BM16_BN64:
      return 1;
    default:
      return 4;
  }
}

int tile_bn(TileShape tile) {
  switch (tile) {
    case TileShape::BM64_BN128:
    case TileShape::BM32_BN128:
      return 128;
    case TileShape::BM32_BN64:
    case TileShape::BM16_BN64:
      return 64;
    default:
      return 128;
  }
}

}

struct Plan {
  int m = 0;
  int n = 0;
  int width = 0;
  int b_pad_ld = 0;
  TileShape tile = TileShape::BM64_BN128;
  int bm_bundles = 4;
  int bn = 128;
  Stats info;

  std::vector<void*> allocations;
  int* sb_ptr = nullptr;
  int* seg_ids = nullptr;
  int* plane_map = nullptr;
  __half* planes = nullptr;
  int* row_perm = nullptr;

  int* rem_row_ptr = nullptr;
  int* rem_col_idx = nullptr;
  __half* rem_values = nullptr;
  int* rem_active_rows = nullptr;

  __half* b_buf = nullptr;
  float* c_buf = nullptr;

  ~Plan() {
    for (void* p : allocations) {
      cudaFree(p);
    }
  }

  template <class T>
  T* alloc_device(std::size_t count) {
    if (count == 0) return nullptr;
    T* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(T)));
    try {
      allocations.push_back(ptr);
    } catch (...) {
      cudaFree(ptr);
      throw;
    }
    info.device_bytes += count * sizeof(T);
    return ptr;
  }

  template <class D, class H>
  void upload(D*& dst, const std::vector<H>& host) {
    static_assert(sizeof(D) == sizeof(H), "upload ABI mismatch");
    dst = alloc_device<D>(host.size());
    if (dst) {
      check_cuda(cudaMemcpy(dst, host.data(), host.size() * sizeof(H),
                            cudaMemcpyHostToDevice));
    }
  }

  std::size_t b_buf_elements() const {
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(b_pad_ld);
  }

  std::size_t c_buf_elements() const {
    return static_cast<std::size_t>(m) * static_cast<std::size_t>(width);
  }
};

Plan* create(int m, int n, int width, const int* row_ptr, const int* col_idx,
             const float* values, Config config) {
  if (width < 0 || width > 65535 * 64) {
    throw std::invalid_argument("vcsr_tc: feature width out of grid bounds");
  }

  const TileShape selected = resolve_tile_shape(config.tile_shape, m, width);
  const int bm_bundles = tile_bm_bundles(selected);
  const int bn = tile_bn(selected);
  const bool nnz_order = (config.row_order == RowOrder::NnzDescending);

  auto t0 = Clock::now();
  const PackedMatrix packed =
      pack_vcsr_tc(m, n, row_ptr, col_idx, values, config.rho, bm_bundles, nnz_order);

  auto plan = std::make_unique<Plan>();
  plan->m = m;
  plan->n = n;
  plan->width = width;
  plan->b_pad_ld = ceil_div(width, 16) * 16;
  plan->tile = selected;
  plan->bm_bundles = bm_bundles;
  plan->bn = bn;

  auto& s = plan->info;
  s.selected_tile = selected;
  s.row_order = config.row_order;
  s.rho = config.rho;
  s.nnz = packed.nnz;
  s.plane_blocks = packed.plane_blocks;
  s.super_bundles = packed.sb_ptr.empty() ? 0 : packed.sb_ptr.size() - 1;
  s.union_segments = packed.seg_ids.size();
  s.active_bundle_slots = packed.active_bundle_slots;
  s.admitted_entries = packed.admitted_entries;
  s.remainder_entries = packed.rem_col_idx.size();
  s.remainder_rows = packed.rem_active_rows.size();
  s.useful_fmas = packed.nnz * static_cast<std::uint64_t>(width);
  s.issued_tc_fmas =
      packed.plane_blocks * static_cast<std::uint64_t>(kPlaneElements) *
      static_cast<std::uint64_t>(ceil_div(width, bn) * bn);
  s.remainder_fmas =
      s.remainder_entries * static_cast<std::uint64_t>(width + (width & 1));
  s.pack_host_ms = elapsed_ms(t0);

  auto t1 = Clock::now();
  int dev = 0;
  cudaDeviceProp prop{};
  check_cuda(cudaGetDevice(&dev));
  check_cuda(cudaGetDeviceProperties(&prop, dev));
  if (prop.major < 8) {
    throw std::runtime_error("vcsr_tc: requires SM80+ (Ampere/Hopper)");
  }

  if (s.plane_blocks > 0) {
    plan->upload(plan->sb_ptr, packed.sb_ptr);
    plan->upload(plan->seg_ids, packed.seg_ids);
    plan->upload(plan->plane_map, packed.plane_map);
    plan->upload(plan->planes, packed.planes);
    if (packed.reordered) {
      plan->upload(plan->row_perm, packed.row_perm);
    }
    s.plane_bytes = packed.planes.size() * sizeof(__half);
    s.metadata_bytes =
        (packed.sb_ptr.size() + packed.seg_ids.size() + packed.plane_map.size() +
         packed.row_perm.size()) *
        sizeof(int);
  }

  if (s.remainder_entries > 0) {
    plan->upload(plan->rem_row_ptr, packed.rem_row_ptr);
    plan->upload(plan->rem_col_idx, packed.rem_col_idx);
    plan->upload(plan->rem_values, packed.rem_values);
    if (s.plane_blocks > 0) {
      plan->upload(plan->rem_active_rows, packed.rem_active_rows);
    }
    s.remainder_bytes =
        (packed.rem_row_ptr.size() + packed.rem_col_idx.size() +
         (s.plane_blocks > 0 ? packed.rem_active_rows.size() : 0)) *
            sizeof(int) +
        packed.rem_values.size() * sizeof(__half);
  }

  if (s.plane_blocks > 0 || s.remainder_entries > 0) {
    plan->b_buf = plan->alloc_device<__half>(plan->b_buf_elements());
  }
  plan->c_buf = plan->alloc_device<float>(plan->c_buf_elements());
  check_cuda(cudaDeviceSynchronize());
  s.upload_device_ms = elapsed_ms(t1);
  return plan.release();
}

void destroy(Plan* plan) {
  if (plan) {
    cudaDeviceSynchronize();
    delete plan;
  }
}

namespace {

cudaError_t launch_compute(Plan* p, const __half* b_ptr, int b_ld, float* c_ptr,
                           cudaStream_t stream) {
  if (!p) return cudaErrorInvalidValue;
  if (p->m == 0 || p->width == 0) return cudaSuccess;
  if (!c_ptr) return cudaErrorInvalidValue;

  const bool has_planes = (p->info.plane_blocks > 0);
  const bool has_rem = (p->info.remainder_entries > 0);
  if (!has_planes && !has_rem) {
    return cudaMemsetAsync(c_ptr, 0, p->c_buf_elements() * sizeof(float), stream);
  }
  if (!b_ptr) return cudaErrorInvalidValue;

  const bool b_aligned16 =
      ((b_ld & 7) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(b_ptr) & 15u) == 0u) &&
      ((p->width == b_ld) || (p->width < b_ld && b_ptr == p->b_buf));

  if (has_planes) {
    const dim3 grid(static_cast<unsigned>(p->info.super_bundles),
                    static_cast<unsigned>(ceil_div(p->width, p->bn)));
    switch (p->tile) {
      case TileShape::BM64_BN128:
        detail::planes_mma_kernel<4, 128, 2, 3><<<grid, 256, 0, stream>>>(
            p->sb_ptr, p->seg_ids, p->plane_map, p->planes, p->row_perm, b_ptr,
            p->m, p->n, p->width, b_ld, b_aligned16, c_ptr);
        break;
      case TileShape::BM32_BN128:
        detail::planes_mma_kernel<2, 128, 2, 3><<<grid, 128, 0, stream>>>(
            p->sb_ptr, p->seg_ids, p->plane_map, p->planes, p->row_perm, b_ptr,
            p->m, p->n, p->width, b_ld, b_aligned16, c_ptr);
        break;
      case TileShape::BM32_BN64:
        detail::planes_mma_kernel<2, 64, 2, 3><<<grid, 128, 0, stream>>>(
            p->sb_ptr, p->seg_ids, p->plane_map, p->planes, p->row_perm, b_ptr,
            p->m, p->n, p->width, b_ld, b_aligned16, c_ptr);
        break;
      case TileShape::BM16_BN64:
        detail::planes_mma_kernel<1, 64, 4, 3><<<grid, 128, 0, stream>>>(
            p->sb_ptr, p->seg_ids, p->plane_map, p->planes, p->row_perm, b_ptr,
            p->m, p->n, p->width, b_ld, b_aligned16, c_ptr);
        break;
      default:
        return cudaErrorInvalidValue;
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (!has_rem) return cudaSuccess;
  }

  const bool b_even_aligned =
      ((b_ld & 1) == 0) &&
      ((reinterpret_cast<std::uintptr_t>(b_ptr) & 3u) == 0u);
  const int feature_tiles = ceil_div(p->width, 256);
  if (has_planes) {
    detail::csr_remainder_kernel<true>
        <<<dim3(static_cast<unsigned>(p->info.remainder_rows), feature_tiles), 128, 0, stream>>>(
            p->rem_active_rows, p->rem_row_ptr, p->rem_col_idx, p->rem_values,
            b_ptr, b_ld, p->width, b_even_aligned, c_ptr);
  } else {
    detail::csr_remainder_kernel<false>
        <<<dim3(static_cast<unsigned>(p->m), feature_tiles), 128, 0, stream>>>(
            nullptr, p->rem_row_ptr, p->rem_col_idx, p->rem_values, b_ptr, b_ld,
            p->width, b_even_aligned, c_ptr);
  }
  return cudaGetLastError();
}

}

cudaError_t run_fp16(Plan* plan, const __half* b_fp16, float* c_fp32,
                     cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  return launch_compute(plan, b_fp16, plan->width, c_fp32, stream);
}

cudaError_t prepare_b_fp32(Plan* plan, const float* b_fp32, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  if (!plan->b_buf) return cudaSuccess;
  if (!b_fp32) return cudaErrorInvalidValue;
  const std::size_t count = plan->b_buf_elements();
  const int blocks = static_cast<int>(
      std::min<std::size_t>((count + 255) / 256, 65535));
  if (plan->b_pad_ld == plan->width) {
    detail::cast_fp32_to_fp16_kernel<false><<<blocks, 256, 0, stream>>>(
        b_fp32, plan->b_buf, count, plan->width, plan->b_pad_ld);
  } else {
    detail::cast_fp32_to_fp16_kernel<true><<<blocks, 256, 0, stream>>>(
        b_fp32, plan->b_buf, count, plan->width, plan->b_pad_ld);
  }
  return cudaGetLastError();
}

cudaError_t run_prepared(Plan* plan, float* c_fp32, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  return launch_compute(plan, plan->b_buf, plan->b_pad_ld, c_fp32, stream);
}

cudaError_t run(Plan* plan, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  return launch_compute(plan, plan->b_buf, plan->b_pad_ld, plan->c_buf, stream);
}

const __half* internal_b(const Plan* plan) { return plan ? plan->b_buf : nullptr; }
const float* internal_c(const Plan* plan) { return plan ? plan->c_buf : nullptr; }
const Stats& stats(const Plan* plan) { return plan->info; }

cudaError_t poison_for_validation(Plan* plan, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  if (plan->b_buf) {
    const cudaError_t rc = cudaMemsetAsync(
        plan->b_buf, 0xff, plan->b_buf_elements() * sizeof(__half), stream);
    if (rc != cudaSuccess) return rc;
  }
  if (plan->c_buf) {
    return cudaMemsetAsync(plan->c_buf, 0xff,
                           plan->c_buf_elements() * sizeof(float), stream);
  }
  return cudaSuccess;
}

}
