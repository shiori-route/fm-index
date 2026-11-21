#include "wavelet_matrix.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

WaveletMatrix::WaveletMatrix(const std::vector<std::uint32_t> &data, bool parallel)
    : size_(data.size()), height_(1), max_value_(0) {
  // Align block boundaries to 64-bit words so bits.set has a single
  // writer per word even when adjacent blocks run on different threads.
  constexpr std::size_t parallel_block_size = 8192;
  const bool use_parallel = parallel && size_ > parallel_block_size;
  const auto block_size = use_parallel ? parallel_block_size : std::max(size_, std::size_t{1});
  const auto blocks = size_ / block_size + (size_ % block_size != 0);

  if (use_parallel) {
    std::uint32_t maximum = 0;
    #pragma omp parallel for schedule(static) reduction(max:maximum)
    for (std::size_t i = 0; i < size_; ++i)
      maximum = std::max(maximum, data[i]);
    max_value_ = maximum;
  } else if (!data.empty()) {
    max_value_ = *std::max_element(data.begin(), data.end());
  }

  if (max_value_ != 0)
    height_ = static_cast<unsigned>(std::bit_width(max_value_));

  levels_.reserve(height_);
  zeros_.reserve(height_);

  std::vector<std::uint32_t> current = data;
  std::vector<std::uint32_t> next(size_);

  for (unsigned level = 0; level < height_; ++level) {
    const unsigned shift = height_ - 1 - level;

    levels_.emplace_back(size_);
    auto &bits = levels_.back();

    // In serial mode the whole level is one block.
    #pragma omp parallel for schedule(static) if(use_parallel)
    for (std::size_t block = 0; block < blocks; ++block) {
      const auto begin = block * block_size;
      const auto end = std::min(size_, begin + block_size);
      for (auto i = begin; i < end; ++i)
        bits.set(i, (current[i] >> shift) & 1U);
    }

    bits.build_rank();
    const auto zero_count = bits.rank0(size_);
    zeros_.push_back(zero_count);

    // Skip the zeros and ones already assigned to earlier blocks in each group.
    #pragma omp parallel for schedule(static) if(use_parallel)
    for (std::size_t block = 0; block < blocks; ++block) {
      const auto begin = block * block_size;
      const auto end = std::min(size_, begin + block_size);
      const auto ones_before = bits.rank1(begin);
      auto zero_pos = begin - ones_before;
      auto one_pos = zero_count + ones_before;
      for (auto i = begin; i < end; ++i) {
        if (bits.access(i))
          next[one_pos++] = current[i];
        else
          next[zero_pos++] = current[i];
      }
    }
    current.swap(next);
  }
}

std::uint32_t WaveletMatrix::access(std::size_t i) const {
  if (i >= size_)
    throw std::out_of_range("WaveletMatrix::access");

  std::uint32_t value = 0;

  for (unsigned level = 0; level < height_; ++level) {
    const auto &bits = levels_[level];
    const bool bit = bits.access(i);

    value = (value << 1) | static_cast<std::uint32_t>(bit);

    if (bit)
      i = zeros_[level] + bits.rank1(i);
    else
      i = bits.rank0(i);
  }

  return value;
}

std::pair<std::size_t, std::size_t>
WaveletMatrix::descend(std::uint32_t value, std::size_t l,
                       std::size_t r) const {
  for (unsigned level = 0; level < height_; ++level) {
    const unsigned shift = height_ - 1 - level;
    const bool bit = ((value >> shift) & 1U) != 0;
    const auto &bits = levels_[level];

    if (bit) {
      l = zeros_[level] + bits.rank1(l);
      r = zeros_[level] + bits.rank1(r);
    } else {
      l = bits.rank0(l);
      r = bits.rank0(r);
    }
  }

  return {l, r};
}

std::size_t WaveletMatrix::rank(std::uint32_t value, std::size_t end) const {
  if (end > size_)
    throw std::out_of_range("WaveletMatrix::rank");

  if (value > max_value_)
    return 0;

  const auto [l, r] = descend(value, 0, end);
  return r - l;
}

std::optional<std::size_t> WaveletMatrix::select(std::uint32_t value,
                                                 std::size_t k) const {
  if (k == 0 || value > max_value_)
    return std::nullopt;

  const auto [l, r] = descend(value, 0, size_);

  if (k > r - l)
    return std::nullopt;

  std::size_t pos = l + k - 1;

  for (unsigned depth = height_; depth > 0; --depth) {
    const unsigned level = depth - 1;
    const unsigned shift = height_ - 1 - level;
    const bool bit = ((value >> shift) & 1U) != 0;
    const auto &bits = levels_[level];

    const auto previous =
        bit ? bits.select1(pos - zeros_[level] + 1) : bits.select0(pos + 1);

    if (!previous)
      throw std::logic_error("Invalid WaveletMatrix mapping");

    pos = *previous;
  }

  return pos;
}

std::size_t WaveletMatrix::size() const noexcept { return size_; }
