#include "benchmark_options.hpp"
#include "fm_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Positions = std::vector<std::size_t>;

struct Workload {
    std::string text;
    std::vector<std::string> patterns;
    std::vector<Positions> expected;
};

Workload make_workload(const Options& options) {
    Workload work;
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<unsigned> byte(0, (1U << options.bit_width) - 1);
    auto random_byte = [&] { return static_cast<char>(byte(rng)); };
    work.text.resize(options.n);
    std::generate(work.text.begin(), work.text.end(), random_byte);
    if (options.build_only) return work;

    const auto length = std::min(options.n, options.pattern_length);
    std::uniform_int_distribution<std::size_t> offset(0, options.n - length);
    work.patterns.reserve(options.query_count);
    for (std::size_t q = 0; q < options.query_count; ++q) {
        auto& pattern = work.patterns.emplace_back(work.text.substr(offset(rng), length));
        if (q % 2 != 0)
            std::generate(pattern.begin(), pattern.end(), random_byte);
    }
    work.expected.resize(std::min<std::size_t>(options.query_count, 100));
    for (std::size_t q = 0; q < work.expected.size(); ++q) {
        const auto& pattern = work.patterns[q];
        for (auto pos = work.text.find(pattern); pos != std::string::npos;
             pos = work.text.find(pattern, pos + 1))
            work.expected[q].push_back(pos);
    }
    return work;
}

std::size_t verify(const Workload& work, std::size_t q, std::size_t count,
                   const Positions& positions) {
    if (positions.size() != count ||
        (q < work.expected.size() && positions != work.expected[q]))
        throw std::runtime_error("FM-index query verification failed");

    const auto& pattern = work.patterns[q];
    std::size_t checksum = 0;
    for (auto pos : positions) {
        if (pos > work.text.size() - pattern.size() ||
            work.text.compare(pos, pattern.size(), pattern) != 0)
            throw std::runtime_error("FM-index position verification failed");
        checksum += pos;
    }
    return checksum;
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct QueryTimes {
    double count = 0, locate = 0;
    std::size_t checksum = 0;
};

QueryTimes run_queries(const FMIndex& index, const Workload& work) {
    QueryTimes times;
    const std::vector<std::string_view> patterns(work.patterns.begin(), work.patterns.end());
    auto start = Clock::now();
    const auto counts = index.count_batch(patterns.data(), patterns.size());
    times.count = elapsed_ms(start);

    // Keep the same batches for all backends. Even a single very frequent
    // pattern must fit, but a batch need not retain every query's matches.
    constexpr std::size_t hit_budget = 1 << 20;
    for (std::size_t first = 0; first < patterns.size();) {
        auto end = first + 1;
        auto hits = counts[first];
        while (end < patterns.size() && end - first < 4096 &&
               hits <= hit_budget && counts[end] <= hit_budget - hits)
            hits += counts[end++];

        start = Clock::now();
        const auto positions = index.locate_batch(patterns.data() + first, end - first);
        times.locate += elapsed_ms(start);
        for (auto q = first; q < end; ++q)
            times.checksum += verify(work, q, counts[q], positions[q - first]);
        first = end;
    }
    return times;
}

void report(std::string_view name, const std::vector<double>& samples) {
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    double variance = 0;
    for (double x : samples)
        variance += (x - mean) * (x - mean);
    std::cout << name << ": mean=" << mean
              << " ms, min=" << *std::min_element(samples.begin(), samples.end())
              << " ms, stddev=" << std::sqrt(variance / samples.size()) << " ms\n";
}

void benchmark(const Options& options) {
    const bool parallel = options.mode != ExecutionMode::serial;
    if (parallel) {
        omp_set_dynamic(0);
        if (options.threads) omp_set_num_threads(options.threads);
    }
    const int threads = parallel ? std::min(omp_get_max_threads(), omp_get_thread_limit()) : 1;
    const auto mode = mode_name(options.mode);
    const auto queries = options.build_only ? 0 : options.query_count;
    const auto length = options.build_only ? 0 : std::min(options.n, options.pattern_length);
    if (options.csv) {
        std::cout << std::setprecision(9);
        if (options.header)
            std::cout << "mode,threads,size,bit_width,queries,pattern_length,build_only,run,"
                         "build_ms,count_ms,locate_ms,checksum\n";
    } else {
        std::cout << "Execution: " << mode << ", CPU threads: " << threads
                  << ", size: " << options.n << ", bit width: " << options.bit_width
                  << ", queries: " << queries << ", pattern length: " << length
                  << ", repeats: " << options.repeats << '\n';
    }
    const auto work = make_workload(options);
    std::vector<double> builds, counts, locates;
    for (std::size_t run = 0; run < options.repeats; ++run) {
        const auto start = Clock::now();
        const FMIndex index(work.text, options.mode);
        const auto build = elapsed_ms(start);
        if (index.size() != options.n)
            throw std::runtime_error("FM-index size verification failed");

        QueryTimes times;
        if (!options.build_only)
            times = run_queries(index, work);
        if (options.csv) {
            std::cout << mode << ',' << threads << ',' << options.n << ',' << options.bit_width
                      << ',' << queries << ',' << length << ',' << options.build_only
                      << ',' << run + 1 << ',' << build << ',';
            if (options.build_only) std::cout << ",,";
            else std::cout << times.count << ',' << times.locate << ',' << times.checksum;
            std::cout << '\n';
        } else {
            builds.push_back(build);
            std::cout << "Run " << run + 1 << '/' << options.repeats
                      << ": FM-index build=" << build << " ms";
            if (!options.build_only) {
                counts.push_back(times.count);
                locates.push_back(times.locate);
                std::cout << ", count=" << times.count << " ms, locate=" << times.locate
                          << " ms\n  Checksum: " << times.checksum;
            }
            std::cout << '\n';
        }
    }
    if (options.csv) return;
    std::cout << "\n=== FM-index Performance ===\n";
    report("Index build", builds);
    if (!options.build_only) {
        report("Count", counts);
        report("Locate", locates);
    }
    std::cout << "\n=== Verification ===\nIndex size: PASS\nFM-index queries: "
              << (options.build_only ? "SKIPPED" : "PASS") << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        benchmark(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
