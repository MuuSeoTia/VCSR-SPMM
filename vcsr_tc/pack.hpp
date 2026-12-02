#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vcsr_tc {

namespace detail {

inline std::uint16_t float_to_half_rne(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t exp = (bits >> 23) & 0xffu;
  const std::uint32_t mant = bits & 0x7fffffu;
  if (exp == 0xffu) {
    if (mant == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
    return static_cast<std::uint16_t>(sign | 0x7e00u | (mant >> 13));
  }
  const int unbiased = static_cast<int>(exp) - 127;
  if (unbiased > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (unbiased < -25) return static_cast<std::uint16_t>(sign);
  if (unbiased < -14) {
    const std::uint32_t sig = mant | 0x800000u;
    const int shift = -14 - unbiased;
    const std::uint32_t half_lsb = 1u << (shift + 12);
    const std::uint32_t low_mask = (1u << (shift + 13)) - 1u;
    std::uint32_t sub = sig >> (shift + 13);
    const std::uint32_t rem = sig & low_mask;
    if (rem > half_lsb || (rem == half_lsb && (sub & 1u))) ++sub;
    return static_cast<std::uint16_t>(sign | sub);
  }
  const std::uint32_t h_exp = static_cast<std::uint32_t>(unbiased + 15) << 10;
  std::uint32_t h_mant = mant >> 13;
  const std::uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) return static_cast<std::uint16_t>(sign | (h_exp + 0x400u));
  }
  return static_cast<std::uint16_t>(sign | h_exp | h_mant);
}

inline int checked_i32(std::size_t n) {
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("vcsr_tc: index exceeds int32");
  }
  return static_cast<int>(n);
}

}

struct PackedMatrix {
  static constexpr int kBundleRows = 16;
  static constexpr int kSegmentK = 32;
  static constexpr int kPlaneElements = kBundleRows * kSegmentK;

  int m = 0;
  int n = 0;
  int bm_bundles = 4;
  float rho = 0.0f;
  bool reordered = false;

  std::vector<int> row_perm;

  std::vector<int> sb_ptr;
  std::vector<int> seg_ids;
  std::vector<int> plane_map;
  std::vector<std::uint16_t> planes;

  std::vector<int> rem_row_ptr;
  std::vector<int> rem_col_idx;
  std::vector<std::uint16_t> rem_values;
  std::vector<int> rem_active_rows;

  std::uint64_t nnz = 0;
  std::uint64_t plane_blocks = 0;
  std::uint64_t active_bundle_slots = 0;
  std::uint64_t admitted_entries = 0;
};

inline PackedMatrix pack_vcsr_tc(int m, int n, const int* row_ptr,
                                 const int* col_idx, const float* values,
                                 float rho, int bm_bundles, bool nnz_order) {
  if (m < 0 || n < 0 || m > std::numeric_limits<int>::max() - 64 || !row_ptr ||
      row_ptr[0] != 0 || !std::isfinite(rho) || rho < 0.0f || rho > 1.0f ||
      (bm_bundles != 1 && bm_bundles != 2 && bm_bundles != 4)) {
    throw std::invalid_argument("vcsr_tc: invalid dimensions, CSR header, rho, or bm_bundles");
  }

  for (int r = 0; r < m; ++r) {
    if (row_ptr[r + 1] < row_ptr[r]) {
      throw std::invalid_argument("vcsr_tc: row_ptr must be nondecreasing");
    }
    for (int e = row_ptr[r]; e < row_ptr[r + 1]; ++e) {
      if (!col_idx || !values || col_idx[e] < 0 || col_idx[e] >= n ||
          (e > row_ptr[r] && col_idx[e] <= col_idx[e - 1]) ||
          !std::isfinite(values[e])) {
        throw std::invalid_argument("vcsr_tc: requires finite sorted unique CSR");
      }
      const std::uint16_t h = detail::float_to_half_rne(values[e]);
      if ((h & 0x7c00u) == 0x7c00u) {
        throw std::invalid_argument("vcsr_tc: weight overflows finite FP16");
      }
    }
  }

  PackedMatrix out;
  out.m = m;
  out.n = n;
  out.bm_bundles = bm_bundles;
  out.rho = rho;
  out.reordered = nnz_order;
  out.nnz = static_cast<std::uint64_t>(row_ptr[m]);

  const int super_rows = bm_bundles * PackedMatrix::kBundleRows;
  const int num_sb = (m + super_rows - 1) / super_rows;
  const int padded_rows = num_sb * super_rows;

  std::vector<int> order(m);
  std::iota(order.begin(), order.end(), 0);
  if (nnz_order) {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return (row_ptr[a + 1] - row_ptr[a]) > (row_ptr[b + 1] - row_ptr[b]);
    });
  }
  order.resize(static_cast<std::size_t>(padded_rows), -1);
  if (nnz_order) {
    out.row_perm = order;
  }

  out.sb_ptr.reserve(static_cast<std::size_t>(num_sb) + 1);
  out.sb_ptr.push_back(0);

  struct RemEntry {
    int col;
    std::uint16_t val;
  };
  std::vector<std::vector<RemEntry>> rem_by_orig_row(static_cast<std::size_t>(m));

  struct BlockEntry {
    int local_row;
    int col;
    std::uint16_t val;
  };

  for (int sb = 0; sb < num_sb; ++sb) {
    std::map<int, std::array<int, 4>> union_segs;

    for (int b = 0; b < bm_bundles; ++b) {
      std::map<int, std::vector<BlockEntry>> bundle_slices;
      const int pr0 = (sb * bm_bundles + b) * PackedMatrix::kBundleRows;
      for (int lr = 0; lr < PackedMatrix::kBundleRows; ++lr) {
        const int orig_r = order[static_cast<std::size_t>(pr0 + lr)];
        if (orig_r < 0) continue;
        for (int e = row_ptr[orig_r]; e < row_ptr[orig_r + 1]; ++e) {
          const int c = col_idx[e];
          const std::uint16_t h = detail::float_to_half_rne(values[e]);
          bundle_slices[c / PackedMatrix::kSegmentK].push_back({lr, c, h});
        }
      }

      for (const auto& kv : bundle_slices) {
        const int seg = kv.first;
        const auto& entries = kv.second;
        const float density =
            static_cast<float>(entries.size()) / static_cast<float>(PackedMatrix::kPlaneElements);
        const bool admit = (rho == 0.0f) ? !entries.empty() : (density >= rho);
        if (admit) {
          const int plane_id = detail::checked_i32(out.plane_blocks);
          const std::size_t base = out.planes.size();
          out.planes.resize(base + PackedMatrix::kPlaneElements, 0);
          for (const auto& entry : entries) {
            out.planes[base + static_cast<std::size_t>(entry.local_row) * PackedMatrix::kSegmentK +
                       static_cast<std::size_t>(entry.col % PackedMatrix::kSegmentK)] = entry.val;
          }
          auto it = union_segs.find(seg);
          if (it == union_segs.end()) {
            std::array<int, 4> slots = {-1, -1, -1, -1};
            slots[b] = plane_id;
            union_segs.emplace(seg, slots);
          } else {
            it->second[b] = plane_id;
          }
          ++out.plane_blocks;
          ++out.active_bundle_slots;
          out.admitted_entries += entries.size();
        } else {
          for (const auto& entry : entries) {
            const int orig_r = order[static_cast<std::size_t>(pr0 + entry.local_row)];
            rem_by_orig_row[static_cast<std::size_t>(orig_r)].push_back({entry.col, entry.val});
          }
        }
      }
    }

    for (const auto& kv : union_segs) {
      out.seg_ids.push_back(kv.first);
      for (int b = 0; b < bm_bundles; ++b) {
        out.plane_map.push_back(kv.second[b]);
      }
    }
    out.sb_ptr.push_back(detail::checked_i32(out.seg_ids.size()));
  }

  out.rem_row_ptr.reserve(static_cast<std::size_t>(m) + 1);
  out.rem_row_ptr.push_back(0);
  for (int r = 0; r < m; ++r) {
    auto& row_rem = rem_by_orig_row[static_cast<std::size_t>(r)];
    if (!row_rem.empty()) {
      std::sort(row_rem.begin(), row_rem.end(),
                [](const RemEntry& a, const RemEntry& b) { return a.col < b.col; });
      out.rem_active_rows.push_back(r);
      for (const auto& e : row_rem) {
        out.rem_col_idx.push_back(e.col);
        out.rem_values.push_back(e.val);
      }
    }
    out.rem_row_ptr.push_back(detail::checked_i32(out.rem_col_idx.size()));
  }

  return out;
}

}
