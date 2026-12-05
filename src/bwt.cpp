#include "bwt.hpp"
#include "rotation_sort_cuda.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr std::size_t alphabet_size = 257;
constexpr std::size_t parallel_threshold = 32768;

// order[rank] is a rotation start; classes[start] is its prefix's class.
std::vector<std::size_t> sort_rotations(const std::vector<std::uint32_t> &text,
                                        bool use_parallel) {
  const auto n = text.size();
  std::vector<std::size_t> counts(std::max(alphabet_size, n), 0);
  for (auto symbol : text) {
    if (symbol >= alphabet_size)
      throw std::out_of_range("BWT symbol must be 0-256");
    ++counts[symbol];
  }
  std::vector<std::size_t> order(n), classes(n), shifted(n), next(n);
  // A bucket cursor starts at the number of symbols smaller than its key.
  std::exclusive_scan(counts.begin(), counts.begin() + alphabet_size,
                      counts.begin(), std::size_t{0});
  for (std::size_t start = 0; start < n; ++start) {
    auto &slot = counts[text[start]];
    order[slot++] = start;
  }

  std::size_t class_count = 1;
  classes[order[0]] = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (text[order[i]] != text[order[i - 1]])
      ++class_count;
    classes[order[i]] = class_count - 1;
  }

  for (std::size_t width = 1; width < n && class_count < n;) {
    // Shifting the previous order sorts by the second half. A stable
    // counting sort by the first half then orders pairs of class IDs.
    #pragma omp parallel for schedule(static) if(use_parallel)
    for (std::size_t rank = 0; rank < n; ++rank) {
      const auto second_start = order[rank];
      shifted[rank] = second_start >= width ? second_start - width
                                            : n - (width - second_start);
    }

    std::fill(counts.begin(), counts.begin() + class_count, 0);
    for (auto pos : shifted)
      ++counts[classes[pos]];
    std::exclusive_scan(counts.begin(), counts.begin() + class_count,
                        counts.begin(), std::size_t{0});
    for (auto start : shifted) {
      auto &slot = counts[classes[start]];
      order[slot++] = start;
    }

    // Compare doubled prefixes by the class IDs of their two halves.
    const auto prefix_key = [&](std::size_t start) {
      const auto second_start = start >= n - width ? start - (n - width) : start + width;
      return std::pair{classes[start], classes[second_start]};
    };
    class_count = 1;
    next[order[0]] = 0;
    for (std::size_t i = 1; i < n; ++i) {
      const auto start = order[i];
      if (prefix_key(start) != prefix_key(order[i - 1]))
        ++class_count;
      next[start] = class_count - 1;
    }
    classes.swap(next);
    if (width >= n - width)
      break;
    width *= 2;
  }

  return order;
}
} // namespace

SymbolBWTResult bwt_transform(const std::vector<std::uint32_t> &text, ExecutionMode mode,
                              std::size_t sample_rate) {
  const auto n = text.size();
  if (n == 0)
    return {};

  const bool use_parallel = mode != ExecutionMode::serial && n >= parallel_threshold;
  const auto order = mode == ExecutionMode::cuda
      ? sort_rotations_cuda(text) : sort_rotations(text, use_parallel);
  SymbolBWTResult result;
  result.last_column.resize(n);
  if (sample_rate != 0)
    result.sampled_rows.resize(1 + (n - 1) / sample_rate);
  #pragma omp parallel for schedule(static) if(use_parallel)
  for (std::size_t row = 0; row < n; ++row) {
    const auto start = order[row];
    result.last_column[row] = text[start == 0 ? n - 1 : start - 1];
    if (sample_rate != 0 && start % sample_rate == 0)
      result.sampled_rows[start / sample_rate] = row;
    if (start == 0)
      result.primary_index = row;
  }
  return result;
}
