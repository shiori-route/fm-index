#pragma once

#include "wavelet_matrix.hpp"

#include <array>
#include <memory>
#include <string_view>

class CudaQueries {
public:
  virtual ~CudaQueries() = default;
  virtual std::vector<std::size_t> count(const std::string_view* patterns, std::size_t n) const = 0;
  virtual std::vector<std::vector<std::size_t>> locate(const std::string_view* patterns,
                                                       std::size_t n) const = 0;
};

std::shared_ptr<const CudaQueries> make_cuda_queries(
    const WaveletMatrix& matrix, const std::array<std::size_t, 257>& starts,
    const std::vector<std::size_t>& sampled_rows, std::size_t sample_rate);
