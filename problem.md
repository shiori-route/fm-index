# FM-index benchmark on simulated DNA

The experiment measures index construction, count and locate on 154,478, 4,600,000, 12,000,000 and 100,000,000 bases. A fixed seed generates four equally likely symbols and 2,000 patterns of length eight. Each configuration runs once in a fresh process. The serial baseline uses one CPU thread. OpenMP and CUDA use eight host threads.

Run this cell in the Miyabi notebook after loading the `miyabi` extension. The notebook's working directory should contain the `code/` directory.

```bash
%%sub
#PBS -q lecture-mig
#PBS -W group_list=gt81
#PBS -l select=1:mpiprocs=1:ompthreads=8
#PBS -l walltime=00:15:00
#PBS -j oe

set -eo pipefail
cd "$PBS_O_WORKDIR/code"
module purge
module load nvidia/25.9 cuda/12.9
python3 benchmark.py experiment
```

The script compiles for Hopper (SM 90), checks the query checksums across modes, and writes the raw measurements and plot to `results/fm-mig-dna-four-sizes.csv` and `results/fm-mig-dna-four-sizes.svg`. The top row of the figure shows elapsed milliseconds. The bottom row shows speedup over serial for the same input. The first CUDA construction includes initialization. Use `python3 benchmark.py --help` for custom benchmark settings.

# Making Wavelet Matrix from scratch

# Problem

A Wavelet Matrix is a succinct data structure for storing a sequence of integers. It supports efficient queries such as access, rank, and select.

Given an array of $n$ non-negative integers, the goal is to construct a Wavelet Matrix efficiently.

The construction processes the integers bit by bit, from the most significant bit to the least significant bit. 

For each bit position, it builds a bit vector and performs a stable partition of the array.

The sequential construction takes $O(n \log \sigma)$ time, where $\sigma$ is the size of the value domain.


# How the algorithm/baseline code works

The baseline is implemented in C++20 without external libraries.

For each bit level, the algorithm:

1. Extracts the corresponding bit from every integer and stores it in a bit vector.
2. Builds a rank data structure for the bit vector.
3. Counts the number of zeros.
4. Performs a stable partition, placing elements with bit 0 before elements with bit 1 while preserving their relative order.

Repeats the process for the next bit level.

# Where is parallelism

Several parts of the construction can be parallelized:

- Bit extraction: Each element's bit can be extracted independently.
- Zero counting: The number of zero bits can be calculated using reduction.
- Prefix sum / rank construction: Parallel prefix sum can compute the rank information and destination indices for each element.
- Stable partition: After destination indices being computed, elements can be written to their new positions in parallel without conflicts.
