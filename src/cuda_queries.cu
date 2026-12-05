#include "cuda_queries.hpp"

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <algorithm>
#include <stdexcept>

namespace {
// The CUDA BWT builder bounds the indexed text to INT_MAX symbols.
using Index = std::uint32_t;
constexpr Index unsampled = ~Index{0};
struct Range { Index begin, end; };

template<class T>
const T* raw(const thrust::device_vector<T>& v) {
  return thrust::raw_pointer_cast(v.data());
}

struct MatrixView {
  const std::uint64_t* words;
  const Index *prefix, *zeros, *starts, *leaf, *samples;
  Index size, stride;
  unsigned height;

  __host__ __device__ Index ones(unsigned level, Index end) const {
    const Index word = end / 64, offset = end % 64;
    Index count = prefix[level * (stride + 1) + word];
    if (offset) {
      const auto bits = words[level * stride + word] & ((std::uint64_t{1} << offset) - 1);
#ifdef __CUDA_ARCH__
      count += __popcll(bits);
#else
      count += __builtin_popcountll(bits);
#endif
    }
    return count;
  }

  // Descending through the matrix gives the endpoint inside this symbol's leaf.
  // Subtracting the leaf start gives Occ(symbol, end) in the original BWT.
  __host__ __device__ Index extend(unsigned symbol, Index end) const {
    for (unsigned level = 0; level < height; ++level) {
      const Index rank = ones(level, end);
      end = ((symbol >> (height - level - 1)) & 1)
          ? zeros[level] + rank : end - rank;
    }
    return starts[symbol] + (end - leaf[symbol]);
  }

  __host__ __device__ Index lf(Index row) const {
    unsigned symbol = 0;
    for (unsigned level = 0; level < height; ++level) {
      const unsigned bit = (words[level * stride + row / 64] >> (row % 64)) & 1;
      const Index rank = ones(level, row);
      symbol = 2 * symbol + bit;
      row = bit ? zeros[level] + rank : row - rank;
    }
    return starts[symbol] + (row - leaf[symbol]);
  }
};

// One GPU thread performs backward search for one pattern.
struct Search {
  MatrixView matrix;
  const unsigned char* bytes;
  const std::size_t* offsets;

  __host__ __device__ Range operator()(std::size_t q) const {
    Range range{0, matrix.size};
    for (auto i = offsets[q + 1]; i > offsets[q] && range.begin < range.end; --i) {
      const unsigned symbol = 1U + bytes[i - 1];
      if (matrix.starts[symbol] == matrix.starts[symbol + 1]) return {0, 0};
      range = {matrix.extend(symbol, range.begin), matrix.extend(symbol, range.end)};
    }
    return range;
  }
};

// offsets[q] is the beginning of query q's output. Each hit independently
// follows LF until it reaches a sampled text position.
struct RecoverPosition {
  MatrixView matrix;
  const Range* ranges;
  const std::size_t* offsets;
  std::size_t queries;

  __host__ __device__ Index operator()(std::size_t hit) const {
    std::size_t q = 0, end = queries;
    while (q + 1 < end) {
      const auto mid = q + (end - q) / 2;
      if (offsets[mid] <= hit) q = mid;
      else end = mid;
    }
    Index row = ranges[q].begin + static_cast<Index>(hit - offsets[q]);
    Index steps = 0;
    while (matrix.samples[row] == unsampled) {
      row = matrix.lf(row);
      ++steps;
    }
    return (matrix.samples[row] + steps) % matrix.size;
  }
};

template<class T>
std::vector<T> download(const thrust::device_vector<T>& device) {
  std::vector<T> host(device.size());
  thrust::copy(device.begin(), device.end(), host.begin());
  return host;
}
} // namespace

class CudaWaveletIndex final : public CudaQueries {
public:
  CudaWaveletIndex(const WaveletMatrix& matrix, const std::array<std::size_t, 257>& starts,
                   const std::vector<std::size_t>& sampled_rows, std::size_t sample_rate)
      : size_(matrix.size()), height_(matrix.height_) {
    stride_ = matrix.levels_.front().words_.size();
    std::vector<std::uint64_t> words;
    std::vector<Index> prefix;
    for (const auto& bits : matrix.levels_) {
      words.insert(words.end(), bits.words_.begin(), bits.words_.end());
      prefix.insert(prefix.end(), bits.prefix_.begin(), bits.prefix_.end());
    }
    words_.assign(words.begin(), words.end());
    prefix_.assign(prefix.begin(), prefix.end());
    zeros_.assign(matrix.zeros_.begin(), matrix.zeros_.end());

    std::vector<Index> starts_with_end(starts.begin(), starts.end());
    starts_with_end.push_back(size_);
    starts_.assign(starts_with_end.begin(), starts_with_end.end());
    std::vector<Index> leaves(starts.size());
    for (unsigned symbol = 0; symbol < starts.size(); ++symbol)
      leaves[symbol] = matrix.descend(symbol, 0, 0).first;
    leaf_.assign(leaves.begin(), leaves.end());

    std::vector<Index> samples(size_, unsampled);
    for (std::size_t k = 0; k < sampled_rows.size(); ++k)
      samples[sampled_rows[k]] = k * sample_rate;
    samples_.assign(samples.begin(), samples.end());
#ifdef __CUDACC__
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
  }

  std::vector<std::size_t> count(const std::string_view* patterns, std::size_t n) const override {
    const auto ranges = download(search(patterns, n));
    std::vector<std::size_t> counts(n);
    for (std::size_t q = 0; q < n; ++q) counts[q] = ranges[q].end - ranges[q].begin;
    return counts;
  }

  std::vector<std::vector<std::size_t>> locate(const std::string_view* patterns,
                                               std::size_t n) const override {
    const auto ranges = search(patterns, n);
    const auto host_ranges = download(ranges);
    std::vector<std::size_t> offsets(n + 1);
    for (std::size_t q = 0; q < n; ++q)
      offsets[q + 1] = offsets[q] + (host_ranges[q].end - host_ranges[q].begin);

    std::vector<std::vector<std::size_t>> results(n);
    if (offsets.back() == 0) return results;
    thrust::device_vector<std::size_t> device_offsets(offsets.begin(), offsets.end());
    thrust::device_vector<Index> positions(offsets.back());
    const auto hits = thrust::make_counting_iterator(std::size_t{0});
    thrust::transform(hits, hits + positions.size(), positions.begin(),
                      RecoverPosition{view(), raw(ranges), raw(device_offsets), n});
    const auto host = download(positions);
    for (std::size_t q = 0; q < n; ++q) {
      results[q].assign(host.begin() + offsets[q], host.begin() + offsets[q + 1]);
      std::sort(results[q].begin(), results[q].end());
    }
    return results;
  }

private:
  thrust::device_vector<std::uint64_t> words_;
  thrust::device_vector<Index> prefix_, zeros_, starts_, leaf_, samples_;
  Index size_, stride_;
  unsigned height_;

  MatrixView view() const {
    return {raw(words_), raw(prefix_), raw(zeros_), raw(starts_), raw(leaf_), raw(samples_),
            size_, stride_, height_};
  }

  thrust::device_vector<Range> search(const std::string_view* patterns, std::size_t n) const {
    std::vector<unsigned char> bytes;
    std::vector<std::size_t> offsets(n + 1);
    for (std::size_t q = 0; q < n; ++q) {
      if (!patterns[q].empty())
        bytes.insert(bytes.end(), patterns[q].begin(), patterns[q].end());
      offsets[q + 1] = bytes.size();
    }
    thrust::device_vector<unsigned char> device_bytes(bytes.begin(), bytes.end());
    thrust::device_vector<std::size_t> device_offsets(offsets.begin(), offsets.end());
    thrust::device_vector<Range> ranges(n);
    const auto queries = thrust::make_counting_iterator(std::size_t{0});
    thrust::transform(queries, queries + n, ranges.begin(),
                      Search{view(), raw(device_bytes), raw(device_offsets)});
    return ranges;
  }
};

std::shared_ptr<const CudaQueries> make_cuda_queries(
    const WaveletMatrix& matrix, const std::array<std::size_t, 257>& starts,
    const std::vector<std::size_t>& sampled_rows, std::size_t sample_rate) {
  return std::make_shared<CudaWaveletIndex>(matrix, starts, sampled_rows, sample_rate);
}
