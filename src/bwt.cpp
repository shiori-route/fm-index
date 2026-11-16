#include "bwt.hpp"
#include "wavelet_matrix.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

BWTResult bwt_transform(std::string_view text) {
  const std::size_t n = text.size();
  if (n == 0)
    return {};

  std::vector<std::size_t> order(n), classes(n), shifted(n), next(n);
  std::vector<std::size_t> counts(std::max<std::size_t>(256, n), 0);
  for (unsigned char byte : text)
    ++counts[byte];
  for (std::size_t i = 1; i < 256; ++i)
    counts[i] += counts[i - 1];
  for (std::size_t i = n; i > 0; --i)
    order[--counts[static_cast<unsigned char>(text[i - 1])]] = i - 1;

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
    for (std::size_t i = 0; i < n; ++i)
      shifted[i] = order[i] >= width ? order[i] - width
                                     : n - (width - order[i]);
    std::fill(counts.begin(), counts.begin() + class_count, 0);
    for (auto pos : shifted)
      ++counts[classes[pos]];
    for (std::size_t i = 1; i < class_count; ++i)
      counts[i] += counts[i - 1];
    for (std::size_t i = n; i > 0; --i) {
      const auto pos = shifted[i - 1];
      order[--counts[classes[pos]]] = pos;
    }

    const auto second = [n, width](std::size_t pos) {
      return pos >= n - width ? pos - (n - width) : pos + width;
    };
    class_count = 1;
    next[order[0]] = 0;
    for (std::size_t i = 1; i < n; ++i) {
      const auto a = order[i - 1];
      const auto b = order[i];
      if (classes[a] != classes[b] ||
          classes[second(a)] != classes[second(b)])
        ++class_count;
      next[b] = class_count - 1;
    }
    classes.swap(next);
    if (width >= n - width)
      break;
    width *= 2;
  }

  BWTResult result;
  result.last_column.resize(n);
  for (std::size_t row = 0; row < n; ++row) {
    const auto start = order[row];
    result.last_column[row] = text[start == 0 ? n - 1 : start - 1];
    if (start == 0)
      result.primary_index = row;
  }
  return result;
}

std::string bwt_inverse(const BWTResult &result) {
  const std::size_t n = result.last_column.size();
  if ((n == 0 && result.primary_index != 0) ||
      (n != 0 && result.primary_index >= n))
    throw std::out_of_range("BWT primary_index is out of range");
  if (n == 0)
    return {};

  std::array<std::size_t, 256> starts{};
  std::vector<std::uint32_t> bytes;
  bytes.reserve(n);
  for (unsigned char byte : result.last_column) {
    bytes.push_back(byte);
    ++starts[byte];
  }
  std::size_t total = 0;
  for (auto &count : starts) {
    const auto frequency = count;
    count = total;
    total += frequency;
  }

  const WaveletMatrix matrix(bytes);
  std::string text(n, '\0');
  auto row = result.primary_index;
  for (std::size_t remaining = n; remaining > 0; --remaining) {
    const auto byte = matrix.access(row);
    text[remaining - 1] = result.last_column[row];
    // rank counts occurrences in [0, row), so LF is zero-based.
    row = starts[byte] + matrix.rank(byte, row);
  }
  return text;
}
