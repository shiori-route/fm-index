#pragma once

#include "bwt.hpp"

#include <string_view>

struct Options {
  std::size_t n = 1'000'000, repeats = 3, bit_width = 8;
  std::size_t query_count = 1000, pattern_length = 8;
  ExecutionMode mode = ExecutionMode::serial;
  int threads = 0; // Use the OpenMP environment unless explicitly overridden.
  bool build_only = false, csv = false, header = true;
};

Options parse_options(int argc, char** argv);
std::string_view mode_name(ExecutionMode mode);
