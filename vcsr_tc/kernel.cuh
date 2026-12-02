#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace vcsr_tc::detail {

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_or_zero(void* smem_dst,
                                                    const void* gmem_src,
                                                    bool valid) {
  const std::uint32_t dst = smem_u32(smem_dst);
  const int src_bytes = valid ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::
          "r"(dst),
      "l"(gmem_src), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_a_x4(std::uint32_t& a0,
                                              std::uint32_t& a1,
                                              std::uint32_t& a2,
                                              std::uint32_t& a3,
                                              const void* smem_ptr) {
  const std::uint32_t addr = smem_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_b_x4_trans(std::uint32_t& b0,
                                                    std::uint32_t& b1,
                                                    std::uint32_t& b2,
                                                    std::uint32_t& b3,
                                                    const void* smem_ptr) {
  const std::uint32_t addr = smem_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swizzle_a_chunk(int row, int chunk) {
  return chunk ^ (row & 3);
}

__device__ __forceinline__ int swizzle_b_chunk(int row, int chunk) {
  return chunk ^ (row & 7);
}

template <int BM_BUNDLES, int BN, int WARPS_N, int STAGES>
__global__ void planes_mma_kernel(
    const int* __restrict__ sb_ptr, const int* __restrict__ seg_ids,
    const int* __restrict__ plane_map, const __half* __restrict__ planes,
    const int* __restrict__ row_perm, const __half* __restrict__ b_fp16,
    int m, int n, int w, int b_ld, bool b_aligned16, float* __restrict__ c) {
  static_assert(BM_BUNDLES == 1 || BM_BUNDLES == 2 || BM_BUNDLES == 4);
  static_assert(BN == 64 || BN == 128);
  static_assert((BN / WARPS_N) % 16 == 0);
  static_assert(STAGES >= 2);

  constexpr int kBundleRows = 16;
  constexpr int kSegK = 32;
  constexpr int kPlaneChunks = (kBundleRows * kSegK) / 8;
  constexpr int kAChunksPerRow = kSegK / 8;
  constexpr int kBChunksPerRow = BN / 8;
  constexpr int kBChunks = kSegK * kBChunksPerRow;
  constexpr int kThreads = BM_BUNDLES * WARPS_N * 32;
  constexpr int kWarpCols = BN / WARPS_N;
  constexpr int kWarpN16 = kWarpCols / 16;
  constexpr int kWarpN8 = kWarpCols / 8;

  __shared__ __align__(128) uint4 smem_a[STAGES][BM_BUNDLES][kPlaneChunks];
  __shared__ __align__(128) uint4 smem_b[STAGES][kBChunks];

  const int sb = blockIdx.x;
  const int f0 = blockIdx.y * BN;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / WARPS_N;
  const int warp_n = warp % WARPS_N;

  const int begin = sb_ptr[sb];
  const int end = sb_ptr[sb + 1];
  const int len = end - begin;

  if (len == 0) {
    const int pr_base = sb * BM_BUNDLES * kBundleRows;
    for (int i = tid; i < BM_BUNDLES * kBundleRows * BN; i += kThreads) {
      const int pr = pr_base + i / BN;
      const int col = f0 + i % BN;
      if (col < w) {
        const int out_row = row_perm ? row_perm[pr] : pr;
        if (out_row >= 0 && out_row < m) {
          c[static_cast<std::size_t>(out_row) * w + col] = 0.0f;
        }
      }
    }
    return;
  }

  float acc[kWarpN8][4];
#pragma unroll
  for (int nt = 0; nt < kWarpN8; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

  auto stage_segment = [&](int u, int stage) {
    const int* pmap = plane_map + static_cast<std::size_t>(u) * BM_BUNDLES;
    for (int i = tid; i < BM_BUNDLES * kPlaneChunks; i += kThreads) {
      const int b_idx = i / kPlaneChunks;
      const int local = i % kPlaneChunks;
      const int r = local / kAChunksPerRow;
      const int ch = local % kAChunksPerRow;
      const int pid = pmap[b_idx];
      if (pid >= 0) {
        const uint4* src =
            reinterpret_cast<const uint4*>(planes + static_cast<std::size_t>(pid) * 512) +
            local;
        cp_async_16_or_zero(&smem_a[stage][b_idx][r * kAChunksPerRow + swizzle_a_chunk(r, ch)],
                            src, true);
      }
    }

    const int k0 = seg_ids[u] * kSegK;
    if (b_aligned16) {
      for (int i = tid; i < kBChunks; i += kThreads) {
        const int r = i / kBChunksPerRow;
        const int ch = i % kBChunksPerRow;
        const int gk = k0 + r;
        const int gf = f0 + ch * 8;
        const bool valid = (gk < n) && (gf < b_ld);
        const void* src = valid ? static_cast<const void*>(
                                      b_fp16 + static_cast<std::size_t>(gk) * b_ld + gf)
                                : static_cast<const void*>(b_fp16);
        cp_async_16_or_zero(&smem_b[stage][r * kBChunksPerRow + swizzle_b_chunk(r, ch)],
                            src, valid);
      }
    } else {
      for (int i = tid; i < kBChunks; i += kThreads) {
        const int r = i / kBChunksPerRow;
        const int ch = i % kBChunksPerRow;
        const int gk = k0 + r;
        const int gf = f0 + ch * 8;
        alignas(16) __half tmp[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          tmp[e] = (gk < n && gf + e < w)
                       ? b_fp16[static_cast<std::size_t>(gk) * b_ld + (gf + e)]
                       : __float2half(0.0f);
        }
        uint4 packed;
        memcpy(&packed, tmp, sizeof(packed));
        smem_b[stage][r * kBChunksPerRow + swizzle_b_chunk(r, ch)] = packed;
      }
    }
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < len) {
      stage_segment(begin + s, s);
    }
    cp_async_commit();
  }

  const int a_lane_row = lane & 15;
  const int a_lane_k8 = lane >> 4;
  const int b_lane_row = lane & 15;
  const int b_lane_n8 = lane >> 4;
  const int warp_n_chunk_base = (warp_n * kWarpCols) / 8;

  for (int step = 0; step < len; ++step) {
    const int cur_stage = step % STAGES;
    const int next_step = step + STAGES - 1;
    if (next_step < len) {
      stage_segment(begin + next_step, next_step % STAGES);
    }
    cp_async_commit();
    cp_async_wait<STAGES - 1>();
    __syncthreads();

    const int u = begin + step;
    const int pid = plane_map[static_cast<std::size_t>(u) * BM_BUNDLES + warp_m];
    if (pid >= 0) {
#pragma unroll
      for (int ko = 0; ko < 2; ++ko) {
        const int a_chunk = ko * 2 + a_lane_k8;
        std::uint32_t a0, a1, a2, a3;
        ldmatrix_a_x4(
            a0, a1, a2, a3,
            &smem_a[cur_stage][warp_m][a_lane_row * kAChunksPerRow +
                                       swizzle_a_chunk(a_lane_row, a_chunk)]);

        const int bk_row = ko * 16 + b_lane_row;
#pragma unroll
        for (int nt16 = 0; nt16 < kWarpN16; ++nt16) {
          const int b_chunk = warp_n_chunk_base + nt16 * 2 + b_lane_n8;
          std::uint32_t b0, b1, b2, b3;
          ldmatrix_b_x4_trans(
              b0, b1, b2, b3,
              &smem_b[cur_stage][bk_row * kBChunksPerRow +
                                 swizzle_b_chunk(bk_row, b_chunk)]);

          mma_m16n8k16_f32(acc[nt16 * 2][0], acc[nt16 * 2][1], acc[nt16 * 2][2],
                           acc[nt16 * 2][3], a0, a1, a2, a3, b0, b1);
          mma_m16n8k16_f32(acc[nt16 * 2 + 1][0], acc[nt16 * 2 + 1][1],
                           acc[nt16 * 2 + 1][2], acc[nt16 * 2 + 1][3],
                           a0, a1, a2, a3, b2, b3);
        }
      }
    }
    __syncthreads();
  }
  cp_async_wait<0>();

  const int group = lane >> 2;
  const int t = lane & 3;
  const int pr0 = (sb * BM_BUNDLES + warp_m) * kBundleRows + group;
  const int pr1 = pr0 + 8;
  const int out_row0 = row_perm ? row_perm[pr0] : pr0;
  const int out_row1 = row_perm ? row_perm[pr1] : pr1;
  const bool valid_r0 = (out_row0 >= 0 && out_row0 < m);
  const bool valid_r1 = (out_row1 >= 0 && out_row1 < m);
  const bool vec_store =
      ((w & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(c) & 7u) == 0u);

#pragma unroll
  for (int nt = 0; nt < kWarpN8; ++nt) {
    const int col = f0 + warp_n * kWarpCols + nt * 8 + t * 2;
    if (vec_store && col + 1 < w) {
      if (valid_r0) {
        *reinterpret_cast<float2*>(c + static_cast<std::size_t>(out_row0) * w + col) =
            make_float2(acc[nt][0], acc[nt][1]);
      }
      if (valid_r1) {
        *reinterpret_cast<float2*>(c + static_cast<std::size_t>(out_row1) * w + col) =
            make_float2(acc[nt][2], acc[nt][3]);
      }
    } else {
      if (col < w) {
        if (valid_r0) c[static_cast<std::size_t>(out_row0) * w + col] = acc[nt][0];
        if (valid_r1) c[static_cast<std::size_t>(out_row1) * w + col] = acc[nt][2];
      }
      if (col + 1 < w) {
        if (valid_r0) c[static_cast<std::size_t>(out_row0) * w + col + 1] = acc[nt][1];
        if (valid_r1) c[static_cast<std::size_t>(out_row1) * w + col + 1] = acc[nt][3];
      }
    }
  }
}

template <bool Add>
__global__ void csr_remainder_kernel(
    const int* __restrict__ active_rows, const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx, const __half* __restrict__ values,
    const __half* __restrict__ b_fp16, int b_ld, int w, bool b_even_aligned,
    float* __restrict__ c) {
  const int row = Add ? active_rows[blockIdx.x] : static_cast<int>(blockIdx.x);
  const int f = static_cast<int>(blockIdx.y) * 256 + 2 * static_cast<int>(threadIdx.x);
  if (f >= w) return;

  float x = 0.0f;
  float y = 0.0f;
  const int begin = row_ptr[row];
  const int end = row_ptr[row + 1];
  if (b_even_aligned && f + 1 < w) {
    for (int e = begin; e < end; ++e) {
      const float a = __half2float(values[e]);
      const __half2 bv = *reinterpret_cast<const __half2*>(
          b_fp16 + static_cast<std::size_t>(col_idx[e]) * b_ld + f);
      const float2 bf = __half22float2(bv);
      x = fmaf(a, bf.x, x);
      y = fmaf(a, bf.y, y);
    }
  } else {
    for (int e = begin; e < end; ++e) {
      const float a = __half2float(values[e]);
      const std::size_t base = static_cast<std::size_t>(col_idx[e]) * b_ld + f;
      x = fmaf(a, __half2float(b_fp16[base]), x);
      if (f + 1 < w) {
        y = fmaf(a, __half2float(b_fp16[base + 1]), y);
      }
    }
  }

  float* dst = c + static_cast<std::size_t>(row) * w + f;
  if constexpr (Add) {
    dst[0] += x;
    if (f + 1 < w) dst[1] += y;
  } else {
    dst[0] = x;
    if (f + 1 < w) dst[1] = y;
  }
}

template <bool Padded>
__global__ void cast_fp32_to_fp16_kernel(const float* __restrict__ in,
                                         __half* __restrict__ out,
                                         std::size_t count, int w, int bp) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    if constexpr (Padded) {
      const int f = static_cast<int>(i % static_cast<std::size_t>(bp));
      out[i] = __float2half_rn(
          f < w ? in[(i / static_cast<std::size_t>(bp)) * w + f] : 0.0f);
    } else {
      out[i] = __float2half_rn(in[i]);
    }
  }
}

}
