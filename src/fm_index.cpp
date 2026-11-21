#include "fm_index.hpp"

#include <algorithm>
#include <numeric>

namespace {
// Zero is reserved for the sentinel that terminates the indexed text.
std::uint32_t encode_byte(unsigned char byte) {
  return static_cast<std::uint32_t>(byte) + 1;
}

SymbolBWTResult build_bwt(std::string_view text, bool parallel, std::size_t sample_rate) {
  std::vector<std::uint32_t> symbols;
  symbols.reserve(text.size() + 1);
  for (unsigned char byte : text)
    symbols.push_back(encode_byte(byte));
  symbols.push_back(0);
  return bwt_transform(symbols, parallel, sample_rate);
}
} // namespace

FMIndex::FMIndex(std::string_view text, bool parallel)
    : FMIndex(build_bwt(text, parallel, parallel ? sample_rate_ : 0), parallel) {}

FMIndex::FMIndex(const SymbolBWTResult &bwt, bool parallel) : matrix_(bwt.last_column, parallel) {
  for (auto symbol : bwt.last_column)
    ++starts_[symbol];

  // Convert frequencies to offsets in the sorted first column.
  std::exclusive_scan(starts_.begin(), starts_.end(), starts_.begin(), std::size_t{0});

  if (parallel) {
    samples_.reserve(bwt.sampled_rows.size());
    for (std::size_t k = 0; k < bwt.sampled_rows.size(); ++k)
      samples_.emplace(bwt.sampled_rows[k], k * sample_rate_);
    return;
  }

  auto row = bwt.primary_index;
  std::size_t position = 0;
  for (std::size_t i = 0; i < matrix_.size(); ++i) {
    if (position % sample_rate_ == 0)
      samples_.emplace(row, position);
    row = lf(row);
    position = position == 0 ? size() : position - 1;
  }
}

std::size_t FMIndex::lf(std::size_t row) const {
  const auto symbol = matrix_.access(row);
  return starts_[symbol] + matrix_.rank(symbol, row);
}

std::pair<std::size_t, std::size_t>
FMIndex::backward_search(std::string_view pattern) const {
  if (pattern.size() > size())
    return {0, 0};

  std::size_t l = 0;
  std::size_t r = matrix_.size();
  for (std::size_t i = pattern.size(); i > 0 && l < r; --i) {
    const auto symbol = encode_byte(pattern[i - 1]);
    l = starts_[symbol] + matrix_.rank(symbol, l);
    r = starts_[symbol] + matrix_.rank(symbol, r);
  }
  return {l, r};
}

std::size_t FMIndex::count(std::string_view pattern) const {
  const auto [l, r] = backward_search(pattern);
  return r - l;
}

// Each LF step moves one position backward in the indexed text.
std::size_t FMIndex::locate_row(std::size_t row) const {
  std::size_t steps = 0;
  auto sample = samples_.find(row);
  while (sample == samples_.end()) {
    row = lf(row);
    ++steps;
    sample = samples_.find(row);
  }
  return (sample->second + steps) % matrix_.size();
}

std::vector<std::size_t> FMIndex::locate(std::string_view pattern) const {
  const auto [first, end] = backward_search(pattern);
  std::vector<std::size_t> positions;
  positions.reserve(end - first);
  for (auto row = first; row < end; ++row)
    positions.push_back(locate_row(row));
  std::sort(positions.begin(), positions.end());
  return positions;
}

std::size_t FMIndex::size() const noexcept { return matrix_.size() - 1; }
