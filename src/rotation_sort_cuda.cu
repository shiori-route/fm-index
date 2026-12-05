#include "rotation_sort_cuda.hpp"

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace {
using Index = std::uint32_t;

struct ShiftLeft {
  Index n, width;
  __host__ __device__ Index operator()(Index start) const {
    return start >= width ? start - width : n - (width - start);
  }
};

// A boundary starts a new class when either half of two adjacent prefixes differs.
struct ClassBoundary {
  const Index *order, *classes;
  Index n, width;

  __host__ __device__ Index second(Index start) const {
    return start >= n - width ? start - (n - width) : start + width;
  }

  __host__ __device__ Index operator()(Index row) const {
    if (row == 0) return 0;
    const Index a = order[row - 1], b = order[row];
    return classes[a] != classes[b] || classes[second(a)] != classes[second(b)];
  }
};
} // namespace

std::vector<std::size_t> sort_rotations_cuda(const std::vector<std::uint32_t> &text) {
  if (text.empty()) return {};
  if (text.size() > std::numeric_limits<int>::max())
    throw std::length_error("CUDA rotation sort supports at most INT_MAX indexed symbols");
  if (*std::max_element(text.begin(), text.end()) > 256)
    throw std::out_of_range("BWT symbol must be 0-256");

  const auto n = static_cast<Index>(text.size());
  thrust::device_vector<Index> classes(text.begin(), text.end());
  thrust::device_vector<Index> order(n), keys(classes);
  thrust::sequence(order.begin(), order.end());
  thrust::stable_sort_by_key(keys.begin(), keys.end(), order.begin());

  // The shift preserves second-half order. Stable sorting by the first class
  // completes the doubled prefix order, just as in the CPU counting sort.
  const auto rows = thrust::make_counting_iterator(Index{0});
  for (Index width = 1; width < n; width *= 2) {
    thrust::transform(order.begin(), order.end(), order.begin(), ShiftLeft{n, width});
    thrust::gather(order.begin(), order.end(), classes.begin(), keys.begin());
    thrust::stable_sort_by_key(keys.begin(), keys.end(), order.begin());

    ClassBoundary boundary{thrust::raw_pointer_cast(order.data()),
                           thrust::raw_pointer_cast(classes.data()), n, width};
    thrust::transform(rows, rows + n, keys.begin(), boundary);
    thrust::inclusive_scan(keys.begin(), keys.end(), keys.begin());
    thrust::scatter(keys.begin(), keys.end(), order.begin(), classes.begin());
    if (keys.back() == n - 1) break;
  }
  std::vector<std::size_t> result(n);
  thrust::copy(order.begin(), order.end(), result.begin());
  return result;
}
