#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct SymbolBWTResult {
  std::vector<std::uint32_t> last_column;
  std::size_t primary_index = 0;
  // sampled_rows[k] is the sorted row starting at position k * sample_rate.
  std::vector<std::size_t> sampled_rows;
};

// Integer alphabet 0-256, including the FM-index sentinel.
SymbolBWTResult bwt_transform(const std::vector<std::uint32_t> &text, bool parallel = false,
                              std::size_t sample_rate = 0);
