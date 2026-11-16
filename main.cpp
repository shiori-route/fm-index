#include "bwt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::size_t parse_size(const char* text) {
    const std::string input(text);

    if (input.empty() ||
        input.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("Expected a positive integer");
    }

    const auto value = std::stoull(input);
    const auto result = static_cast<std::size_t>(value);

    if (result == 0 || result != value) {
        throw std::out_of_range("Argument is zero or too large");
    }

    return result;
}

struct Statistics {
    double mean = 0;
    double minimum = 0;
    double stddev = 0;
};

Statistics summarize(const std::vector<double>& samples) {
    Statistics result;

    for (double x : samples) {
        result.mean += x;
    }
    result.mean /= samples.size();

    result.minimum = *std::min_element(
        samples.begin(), samples.end());

    double variance = 0;
    for (double x : samples) {
        const double diff = x - result.mean;
        variance += diff * diff;
    }

    variance /= samples.size();
    result.stddev = std::sqrt(variance);

    return result;
}

void report(const std::string& name,
            const std::vector<double>& samples) {
    const auto s = summarize(samples);

    std::cout << name
              << ": mean=" << s.mean
              << " ms, min=" << s.minimum
              << " ms, stddev=" << s.stddev
              << " ms\n";
}

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        bool build_only = false;

        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--build-only") {
                build_only = true;
            } else {
                args.emplace_back(argv[i]);
            }
        }

        if (args.size() > 3) {
            std::cerr
                << "Usage: " << argv[0]
                << " [N] [repeats] [bit_width] [--build-only]\n";
            return 1;
        }

        auto argument = [&](std::size_t index, std::size_t fallback) {
            return index < args.size()
                ? parse_size(args[index].c_str())
                : fallback;
        };

        const std::size_t n = argument(0, 1'000'000);
        const std::size_t repeats = argument(1, 3);
        const std::size_t bit_width = argument(2, 8);

        if (bit_width > 8) {
            throw std::out_of_range("bit_width must be 1-8");
        }

        std::cout << "=== Configuration ===\n"
                  << "N: " << n << '\n'
                  << "Repeats: " << repeats << '\n'
                  << "Bit width: " << bit_width << '\n'
                  << "Mode: " << (build_only ? "build-only" : "full")
                  << "\nGenerating input...\n";

        std::mt19937_64 rng(42);
        std::uniform_int_distribution<unsigned> value_dist(
            0, (1U << bit_width) - 1);
        std::string data(n, '\0');

        for (auto& value : data) {
            value = static_cast<char>(value_dist(rng));
        }

        std::vector<double> build_times;
        std::vector<double> inverse_times;
        build_times.reserve(repeats);
        inverse_times.reserve(repeats);

        for (std::size_t run = 0; run < repeats; ++run) {
            auto start = Clock::now();
            const auto result = bwt_transform(data);
            auto end = Clock::now();
            const double build = elapsed_ms(start, end);
            build_times.push_back(build);

            // Verification is excluded from construction timing.
            if (result.last_column.size() != n ||
                result.primary_index >= n) {
                std::cerr << "Verification failed\n";
                return 1;
            }

            std::cout << "Run " << run + 1 << '/' << repeats
                      << ": build=" << build << " ms";

            if (!build_only) {
                start = Clock::now();
                const auto restored = bwt_inverse(result);
                end = Clock::now();
                const double inverse = elapsed_ms(start, end);
                inverse_times.push_back(inverse);

                if (restored != data) {
                    std::cerr << "\nVerification failed\n";
                    return 1;
                }

                std::cout << ", inverse=" << inverse << " ms";
            }
            std::cout << '\n';
        }

        std::cout << "\n=== Construction Performance ===\n";
        report("Build", build_times);
        std::cout << "Throughput: "
                  << static_cast<double>(n)
                         / (summarize(build_times).mean / 1000.0) / 1e6
                  << " M bytes/s\n";

        if (!build_only) {
            std::cout << "\n=== Inverse Performance ===\n";
            report("Inverse", inverse_times);
        }

        std::cout << "\n=== Verification ===\n"
                  << "Structure: PASS\n"
                  << "Round trip: "
                  << (build_only ? "SKIPPED" : "PASS") << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
