#pragma once

#include <cstddef>
#include <string>
#include <string_view>

struct BWTResult {
  std::string last_column;
  std::size_t primary_index = 0;
};

// Sort cyclic rotations by unsigned byte value; no sentinel is appended.
// Construction takes O(n log n) time and O(n) auxiliary space.
BWTResult bwt_transform(std::string_view text);

// LF mapping uses the existing WaveletMatrix for access/rank queries.
// Empty input requires primary_index == 0; otherwise it must be < n.
std::string bwt_inverse(const BWTResult &result);
