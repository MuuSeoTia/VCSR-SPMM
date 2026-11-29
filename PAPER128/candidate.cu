#include <cuda_fp16.h>
#include <mma.h>
#include <cstddef>

namespace vcsr_paper128 {
namespace wmma = nvcuda::wmma;
namespace {
constexpr int bundle_rows = 16, segment_k = 32, tile_features = 128;
constexpr int plane_size = bundle_rows * segment_k;
constexpr int threads = 256;
constexpr int b_ld = tile_features + 16;

__global__ void planes_kernel(const int* starts, const int* segments,
    const __half* a, const __half* b, int m, int n, int w, int bp,
    bool direct, float* c) {
  __shared__ __align__(32) __half staged[segment_k * b_ld];
  extern __shared__ __align__(32) float scratch[];
  const int r0 = blockIdx.x * bundle_rows, f0 = blockIdx.y * tile_features;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int begin = starts[blockIdx.x], end = starts[blockIdx.x + 1];
  if (begin == end) {
    for (int i = tid; i < bundle_rows * tile_features; i += threads) {
      const int row = r0 + i / tile_features, f = f0 + i % tile_features;
      if (row < m && f < w) c[std::size_t(row) * w + f] = 0.f;
    }
    return;
  }

  constexpr int slab = 16, halves_per_vec = sizeof(uint4) / sizeof(__half);
  constexpr int vecs_per_row = tile_features / halves_per_vec;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum;
  wmma::fill_fragment(accum, 0.f);
  for (int p = begin; p < end; ++p) {
    const int k0 = segments[p] * segment_k;
    for (int i = tid; i < segment_k * vecs_per_row; i += threads) {
      const int k = i / vecs_per_row, f = i % vecs_per_row * halves_per_vec;
      uint4 data = make_uint4(0, 0, 0, 0);
      if (k0 + k < n && f0 + f < bp)
        data = *reinterpret_cast<const uint4*>(b + std::size_t(k0 + k) * bp + f0 + f);
      *reinterpret_cast<uint4*>(staged + k * b_ld + f) = data;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < segment_k; k += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
      wmma::load_matrix_sync(af, a + std::size_t(p) * plane_size + k, segment_k);
      wmma::load_matrix_sync(bf, staged + k * b_ld + warp * slab, b_ld);
      wmma::mma_sync(accum, af, bf, accum);
    }
    if (p + 1 < end) __syncthreads();
  }

  const int f_warp = f0 + warp * slab;
  if (f_warp >= w) return;
  if (direct && r0 + bundle_rows <= m && f_warp + slab <= w) {
    wmma::store_matrix_sync(c + std::size_t(r0) * w + f_warp, accum, w,
                            wmma::mem_row_major);
  } else {
    float* tile = scratch + warp * bundle_rows * slab;
    wmma::store_matrix_sync(tile, accum, slab, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < bundle_rows * slab; i += 32) {
      const int row = r0 + i / slab, f = f_warp + i % slab;
      if (row < m && f < w) c[std::size_t(row) * w + f] = tile[i];
    }
  }
}
}
}
