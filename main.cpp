#include "fm_index.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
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

struct Options {
    std::size_t n = 1'000'000, repeats = 3, bit_width = 8;
    std::size_t query_count = 1000, pattern_length = 8;
    bool parallel = false, build_only = false;
};

Options parse_options(int argc, char** argv) {
    Options options;
    std::vector<std::string_view> args;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--parallel")
            options.parallel = true;
        else if (arg == "--build-only")
            options.build_only = true;
        else
            args.push_back(arg);
    }
    if (args.size() > 5)
        throw std::invalid_argument(std::string("Usage: ") + argv[0] +
            " [N] [repeats] [bit_width] [query_count] [pattern_length] [--build-only] [--parallel]");

    auto argument = [&](std::size_t index, std::size_t fallback) {
        if (index >= args.size()) return fallback;
        const auto arg = args[index];
        const auto end = arg.data() + arg.size();
        std::size_t value{};
        const auto [ptr, error] = std::from_chars(arg.data(), end, value);
        if (error != std::errc{} || ptr != end || value == 0)
            throw std::invalid_argument("Expected a positive integer");
        return value;
    };
    options.n              = argument(0, options.n);
    options.repeats        = argument(1, options.repeats);
    options.bit_width      = argument(2, options.bit_width);
    options.query_count    = argument(3, options.query_count);
    options.pattern_length = argument(4, options.pattern_length);
    if (options.bit_width > 8)
        throw std::out_of_range("bit_width must be 1-8");
    return options;
}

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

QueryTimes run_queries(const FMIndex& index, const Workload& work, bool parallel) {
    QueryTimes times;
    const auto n = work.patterns.size();
    std::vector<std::size_t> counts(n);
    auto start = Clock::now();
    if (parallel) {
        #pragma omp parallel for schedule(static) if(n > 1)
        for (std::size_t q = 0; q < n; ++q)
            counts[q] = index.count(work.patterns[q]);
    } else {
        for (std::size_t q = 0; q < n; ++q)
            counts[q] = index.count(work.patterns[q]);
    }
    times.count = elapsed_ms(start);

    if (!parallel) {
        for (std::size_t q = 0; q < n; ++q) {
            start = Clock::now();
            const auto positions = index.locate(work.patterns[q]);
            times.locate += elapsed_ms(start);
            times.checksum += verify(work, q, counts[q], positions);
        }
        return times;
    }

    // Bound live result sets. Verify after each timed batch.
    const auto capacity = std::min(n, std::size_t{4} * omp_get_max_threads());
    std::vector<Positions> results(capacity);
    for (std::size_t first = 0; first < n;) {
        const auto batch = std::min(capacity, n - first);
        std::exception_ptr failure;
        start = Clock::now();
        #pragma omp parallel for schedule(dynamic, 1) if(batch > 1)
        for (std::size_t i = 0; i < batch; ++i) {
            try {
                results[i] = index.locate(work.patterns[first + i]);
            } catch (...) {
                #pragma omp critical(locate_error)
                failure = std::current_exception();
            }
        }
        times.locate += elapsed_ms(start);
        if (failure) std::rethrow_exception(failure);
        for (std::size_t i = 0; i < batch; ++i)
            times.checksum += verify(work, first + i, counts[first + i], results[i]);
        first += batch;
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
    std::cout << "=== Configuration ===\n"
              << "Execution: " << (options.parallel ? "OpenMP" : "serial") << '\n'
              << "Max threads: " << (options.parallel ? omp_get_max_threads() : 1) << '\n'
              << "N: " << options.n << "\nRepeats: " << options.repeats
              << "\nBit width: " << options.bit_width
              << "\nMode: " << (options.build_only ? "build-only" : "full")
              << "\nGenerating input...\n";
    const auto work = make_workload(options);
    std::vector<double> builds, counts, locates;
    for (std::size_t run = 0; run < options.repeats; ++run) {
        const auto start = Clock::now();
        const FMIndex index(work.text, options.parallel);
        const auto build = elapsed_ms(start);
        builds.push_back(build);
        if (index.size() != options.n)
            throw std::runtime_error("FM-index size verification failed");

        std::cout << "Run " << run + 1 << '/' << options.repeats
                  << ": FM-index build=" << build << " ms";
        if (!options.build_only) {
            const auto times = run_queries(index, work, options.parallel);
            counts.push_back(times.count);
            locates.push_back(times.locate);
            std::cout << ", count=" << times.count << " ms, locate=" << times.locate
                      << " ms\n  Checksum: " << times.checksum;
        }
        std::cout << '\n';
    }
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
