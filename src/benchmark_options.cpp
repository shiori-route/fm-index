#include "benchmark_options.hpp"

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr std::string_view usage = R"(Usage: fm_bench [options]
  --mode serial|omp|cuda   CUDA runs BWT sorting, backward search and LF location on GPU.
  --threads N              CPU workers for omp/cuda (default: OpenMP environment).
  --size N                 Text bytes (default: 1000000).
  --repeats N              Repetitions on identical input (default: 3).
  --bits N                 Random symbol bit width, 1-8 (default: 8).
  --queries N              Number of patterns (default: 1000).
  --pattern-length N       Bytes per pattern, capped at text size (default: 8).
  --build-only             Measure only index construction.
  --csv [--no-header]      Print one CSV row per repetition.
  --help                   Print this help.
Legacy: [N [repeats [bit_width [query_count [pattern_length]]]]] [--parallel]
)";

std::size_t positive(std::string_view value) {
  std::size_t n{};
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || n == 0)
    throw std::invalid_argument("Expected a positive integer, got '" + std::string(value) + "'");
  return n;
}
} // namespace

std::string_view mode_name(ExecutionMode mode) {
  switch (mode) {
    case ExecutionMode::serial: return "serial";
    case ExecutionMode::omp: return "omp";
    case ExecutionMode::cuda: return "cuda";
  }
  throw std::logic_error("Unknown execution mode");
}

Options parse_options(int argc, char** argv) {
  Options options;
  std::size_t* positional[] = {&options.n, &options.repeats, &options.bit_width,
                               &options.query_count, &options.pattern_length};
  std::size_t pos = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto value = [&]() -> std::string_view {
      if (++i == argc)
        throw std::invalid_argument("Missing value for " + std::string(arg));
      return argv[i];
    };
    if (arg == "--help") {
      std::cout << usage;
      std::exit(0);
    } else if (arg == "--mode") {
      const auto name = value();
      if (name == "serial") options.mode = ExecutionMode::serial;
      else if (name == "omp") options.mode = ExecutionMode::omp;
      else if (name == "cuda") options.mode = ExecutionMode::cuda;
      else throw std::invalid_argument("Expected --mode serial, omp or cuda");
    } else if (arg == "--parallel") options.mode = ExecutionMode::omp;
    else if (arg == "--size") options.n = positive(value());
    else if (arg == "--repeats") options.repeats = positive(value());
    else if (arg == "--bits") options.bit_width = positive(value());
    else if (arg == "--queries") options.query_count = positive(value());
    else if (arg == "--pattern-length") options.pattern_length = positive(value());
    else if (arg == "--build-only") options.build_only = true;
    else if (arg == "--csv") options.csv = true;
    else if (arg == "--no-header") options.header = false;
    else if (arg == "--threads") {
      const auto threads = positive(value());
      if (threads > std::numeric_limits<int>::max())
        throw std::out_of_range("Thread count exceeds INT_MAX");
      options.threads = static_cast<int>(threads);
    } else if (!arg.empty() && arg.front() != '-' && pos < 5) {
      *positional[pos++] = positive(arg);
    } else {
      throw std::invalid_argument("Unexpected argument '" + std::string(arg) + "' (see --help)");
    }
  }
  if (options.bit_width > 8) throw std::out_of_range("--bits must be 1-8");
  if (!options.csv && !options.header) throw std::invalid_argument("--no-header requires --csv");
  if (options.mode == ExecutionMode::serial && options.threads > 1)
    throw std::invalid_argument("Serial mode uses one thread; select --mode omp or cuda");
  return options;
}
