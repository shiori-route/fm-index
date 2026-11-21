#pragma once

#include "bwt.hpp"
#include "wavelet_matrix.hpp"

#include <array>
#include <cstddef>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

class FMIndex {
public:
  explicit FMIndex(std::string_view text, bool parallel = false);

  // Empty patterns match all size() + 1 boundaries, including the end.
  std::size_t count(std::string_view pattern) const;
  std::vector<std::size_t> locate(std::string_view pattern) const;
  std::size_t size() const noexcept;

private:
  explicit FMIndex(const SymbolBWTResult &bwt, bool parallel);

  static constexpr std::size_t sample_rate_ = 32;
  WaveletMatrix matrix_;
  std::array<std::size_t, 257> starts_{};
  std::unordered_map<std::size_t, std::size_t> samples_;

  std::pair<std::size_t, std::size_t>
  backward_search(std::string_view pattern) const;
  std::size_t locate_row(std::size_t row) const;
  std::size_t lf(std::size_t row) const;
};
