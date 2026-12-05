#include "fm_index.hpp"
#include "cuda_queries.hpp"

#include <algorithm>
#include <numeric>
#include <exception>

namespace {
// Zero is reserved for the sentinel that terminates the indexed text.
std::uint32_t encode_byte(unsigned char byte) {
  return static_cast<std::uint32_t>(byte) + 1;
}

SymbolBWTResult build_bwt(std::string_view text, ExecutionMode mode, std::size_t sample_rate) {
  std::vector<std::uint32_t> symbols;
  symbols.reserve(text.size() + 1);
  for (unsigned char byte : text)
    symbols.push_back(encode_byte(byte));
  symbols.push_back(0);
  return bwt_transform(symbols, mode, sample_rate);
}
} // namespace

FMIndex::FMIndex(std::string_view text, bool parallel)
    : FMIndex(text, parallel ? ExecutionMode::omp : ExecutionMode::serial) {}

FMIndex::FMIndex(std::string_view text, ExecutionMode mode)
    : FMIndex(build_bwt(text, mode, sample_rate_), mode) {}

FMIndex::FMIndex(const SymbolBWTResult &bwt, ExecutionMode mode)
    : mode_(mode), matrix_(bwt.last_column, mode != ExecutionMode::serial) {
  for (auto symbol : bwt.last_column)
    ++starts_[symbol];

  // Convert frequencies to offsets in the sorted first column.
  std::exclusive_scan(starts_.begin(), starts_.end(), starts_.begin(), std::size_t{0});

  if (mode == ExecutionMode::cuda) {
    gpu_ = make_cuda_queries(matrix_, starts_, bwt.sampled_rows, sample_rate_);
    return;
  }
  samples_.reserve(bwt.sampled_rows.size());
  for (std::size_t k = 0; k < bwt.sampled_rows.size(); ++k)
    samples_.emplace(bwt.sampled_rows[k], k * sample_rate_);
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
  if (gpu_) return gpu_->count(&pattern, 1).front();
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
  if (gpu_) {
    auto result = gpu_->locate(&pattern, 1);
    return std::move(result.front());
  }
  const auto [first, end] = backward_search(pattern);
  std::vector<std::size_t> positions;
  positions.reserve(end - first);
  for (auto row = first; row < end; ++row)
    positions.push_back(locate_row(row));
  std::sort(positions.begin(), positions.end());
  return positions;
}

std::size_t FMIndex::size() const noexcept { return matrix_.size() - 1; }

std::vector<std::size_t> FMIndex::count_batch(const std::string_view* patterns, std::size_t n) const {
  if (gpu_) return gpu_->count(patterns, n);
  std::vector<std::size_t> counts(n);
  #pragma omp parallel for schedule(static) if(mode_ == ExecutionMode::omp && n > 1)
  for (std::size_t i = 0; i < n; ++i)
    counts[i] = count(patterns[i]);
  return counts;
}

std::vector<std::vector<std::size_t>> FMIndex::locate_batch(const std::string_view* patterns,
                                                            std::size_t n) const {
  if (gpu_) return gpu_->locate(patterns, n);
  std::vector<std::vector<std::size_t>> positions(n);
  std::exception_ptr failure;
  #pragma omp parallel for schedule(dynamic, 1) if(mode_ == ExecutionMode::omp && n > 1)
  for (std::size_t i = 0; i < n; ++i) {
    try {
      positions[i] = locate(patterns[i]);
    } catch (...) {
      #pragma omp critical(locate_error)
      failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
  return positions;
}
