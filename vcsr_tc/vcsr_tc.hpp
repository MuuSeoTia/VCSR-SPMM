#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace vcsr_tc {

inline constexpr const char* kVersion = "vcsr-tc-hopper-s32-v1";
inline constexpr int kBundleRows = 16;
inline constexpr int kSegmentK = 32;
inline constexpr int kPlaneElements = kBundleRows * kSegmentK;

enum class RowOrder : int {
  Natural = 0,
  NnzDescending = 1,
};

enum class TileShape : int {
  Auto = 0,
  BM64_BN128 = 1,
  BM32_BN128 = 2,
  BM32_BN64 = 3,
  BM16_BN64 = 4,
};

struct Config {
  float rho = 0.0f;
  RowOrder row_order = RowOrder::Natural;
  TileShape tile_shape = TileShape::Auto;
};

struct Stats {
  double pack_host_ms = 0.0;
  double upload_device_ms = 0.0;
  TileShape selected_tile = TileShape::BM64_BN128;
  RowOrder row_order = RowOrder::Natural;
  float rho = 0.0f;
  std::uint64_t nnz = 0;
  std::uint64_t plane_blocks = 0;
  std::uint64_t super_bundles = 0;
  std::uint64_t union_segments = 0;
  std::uint64_t active_bundle_slots = 0;
  std::uint64_t admitted_entries = 0;
  std::uint64_t remainder_entries = 0;
  std::uint64_t remainder_rows = 0;
  std::size_t plane_bytes = 0;
  std::size_t metadata_bytes = 0;
  std::size_t remainder_bytes = 0;
  std::size_t device_bytes = 0;
  std::uint64_t useful_fmas = 0;
  std::uint64_t issued_tc_fmas = 0;
  std::uint64_t remainder_fmas = 0;
};

struct Plan;

Plan* create(int m, int n, int width, const int* row_ptr, const int* col_idx,
             const float* values, Config config = {});

void destroy(Plan* plan);

cudaError_t run_fp16(Plan* plan, const __half* b_fp16, float* c_fp32,
                     cudaStream_t stream = 0);

cudaError_t prepare_b_fp32(Plan* plan, const float* b_fp32,
                           cudaStream_t stream = 0);
cudaError_t run_prepared(Plan* plan, float* c_fp32, cudaStream_t stream = 0);
cudaError_t run(Plan* plan, cudaStream_t stream = 0);

const __half* internal_b(const Plan* plan);
const float* internal_c(const Plan* plan);
const Stats& stats(const Plan* plan);

cudaError_t poison_for_validation(Plan* plan, cudaStream_t stream = 0);

}
