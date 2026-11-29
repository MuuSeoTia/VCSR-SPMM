#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cstddef>

namespace vcsr_tc2 {
__global__ void band_direct(const int* starts, const int4* hdr,
    const int3* item, const uint2* strips, const unsigned short* planes,
    const __half* b16k, int np, float* c, int m, int width, float inv) {
  using namespace nvcuda;
  extern __shared__ __align__(32) unsigned char smem[];
  __half* sb = reinterpret_cast<__half*>(smem);
  float* sacc = reinterpret_cast<float*>(sb + 32*32);
  float* scr = sacc + 16*16*32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int band = blockIdx.x, k0 = blockIdx.y*32, b0 = band*16;
  for (int i=tid; i<16*16*32; i+=512) sacc[i]=0;
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[2];
  for (int t=0;t<2;++t) wmma::fill_fragment(acc[t],0.f);
  for (int it=starts[band];it<starts[band+1];++it) {
    const int4 h=hdr[it];
    for (int i=tid;i<32*32;i+=512) {
      int k=i%32, d=i/32;
      sb[k*32+d] = k0+k<width ? b16k[std::size_t(k0+k)*np+h.x*32+d]
                             : __float2half(0.f);
    }
    __syncthreads();
    for (int j=0;j<h.y;++j) {
      const int3 pi=item[h.w+j];
      if (pi.x-b0!=warp) continue;
      const __half* pl=reinterpret_cast<const __half*>(planes)+std::size_t(pi.y)*512;
      wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af;
      for (int oct=0;oct<32;oct+=16) {
        wmma::load_matrix_sync(af,pl+oct,32);
        for (int t=0;t<2;++t) {
          wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bf;
          wmma::load_matrix_sync(bf,sb+t*16*32+oct,32);
          wmma::mma_sync(acc[t],af,bf,acc[t]);
        }
      }
    }
    for (int j=h.y;j<h.y+h.z;++j) {
      const int3 si=item[h.w+j];
      if (si.x-b0!=warp) continue;
      for (int e=si.y;e<si.z;++e) {
        const uint2 rec=strips[e];
        const unsigned row=rec.y&0xffffu, delta=rec.y>>16;
        float* dst=sacc+(warp*16+row)*32;
        for (int k=lane;k<32;k+=32)
          dst[k] += __uint_as_float(rec.x)*__half2float(sb[k*32+delta]);
      }
    }
    __syncthreads();
  }
  float* mine=scr+warp*16*32;
  for (int t=0;t<2;++t)
    wmma::store_matrix_sync(mine+t*16,acc[t],32,wmma::mem_row_major);
  __syncthreads();
  for (int i=lane;i<16*32;i+=32) {
    int r=i/32,k=i%32,row=band*256+warp*16+r;
    if (row<m && k0+k<width)
      c[std::size_t(k0+k)*m+row]=(mine[i]+sacc[(warp*16+r)*32+k])*inv;
  }
}
}
