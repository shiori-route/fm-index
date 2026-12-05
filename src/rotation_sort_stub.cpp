#include "rotation_sort_cuda.hpp"
#include "cuda_queries.hpp"

#include <stdexcept>

std::vector<std::size_t> sort_rotations_cuda(const std::vector<std::uint32_t> &) {
  throw std::runtime_error("CUDA mode requires 'make cuda' and build/fm_bench_cuda");
}

std::shared_ptr<const CudaQueries> make_cuda_queries(
    const WaveletMatrix&, const std::array<std::size_t, 257>&,
    const std::vector<std::size_t>&, std::size_t) {
  throw std::runtime_error("CUDA queries require build/fm_bench_cuda");
}
