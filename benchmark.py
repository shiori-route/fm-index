"""Run FM-index benchmarks across text sizes, execution modes and CPU thread counts."""

import argparse
import csv
import io
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def print_comparison(rows):
    # Each configuration starts a new process. Keep the first run separate.
    groups = {}
    checksums = {}
    for row in rows:
        size = row["size"]
        if checksums.setdefault(size, row["checksum"]) != row["checksum"]:
            raise ValueError(f"query checksums differ for size={size}")
        phase = "first" if row["run"] == "1" else "warm"
        key = size, phase, row["mode"], row["threads"]
        groups.setdefault(key, []).append(row)

    metrics = [field for field in ("build_ms", "count_ms", "locate_ms") if rows[0][field]]
    print("size phase mode threads", *(f"{m} {m[:-3]}_speedup" for m in metrics))
    for (size, phase, mode, threads), samples in groups.items():
        baseline = groups[size, phase, "serial", "1"]
        columns = []
        for metric in metrics:
            ms = median(float(r[metric]) for r in samples)
            serial_ms = median(float(r[metric]) for r in baseline)
            columns.extend([f"{ms:.4f}", f"{serial_ms / ms:.2f}x" if ms else "n/a"])
        print(size, phase, mode, threads, *columns)


ROOT = Path(__file__).resolve().parent
DNA_SIZES = (154_478, 4_600_000, 12_000_000, 100_000_000)
MODES = ("serial", "omp", "cuda")
METRICS = ("build_ms", "count_ms", "locate_ms")


def configurations(sizes, modes, threads):
    for size in dict.fromkeys(sizes):
        for mode in dict.fromkeys(modes):
            for workers in ([1] if mode == "serial" else dict.fromkeys(threads)):
                yield size, mode, workers


def benchmark_command(binary, config, flags):
    size, mode, workers = config
    return [str(binary), "--size", str(size), "--mode", mode, "--threads", str(workers), *flags]


def write_figure(path, rows):
    """Plot first-run wall times and speedups on logarithmic axes."""
    colors = {"serial": "#515863", "omp": "#1869a2", "cuda": "#117952"}
    data = {(r["mode"], int(r["size"])): r for r in rows}
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1080", height="560",
                     viewBox="0 0 1080 560", style="background:white;font:13px sans-serif")
    ET.SubElement(svg, "rect", width="100%", height="100%", fill="white")

    def label(x, y, message, **attributes):
        ET.SubElement(svg, "text", x=str(x), y=str(y), **attributes).text = message

    label(20, 32, "FM-index performance on simulated DNA", style="font-size:22px")
    label(20, 55, "Miyabi MIG | first run | 2,000 queries of length 8")
    for x, mode, name in zip((580, 680, 870), MODES, ("Serial", "OpenMP (8 CPU threads)", "CUDA (8 CPU threads)")):
        label(x, 32, name, fill=colors[mode])

    sizes = sorted({n for _, n in data})
    for col, metric in enumerate(METRICS):
        left, width = 67 + col * 355, 255
        xs = [left + width * math.log(n / sizes[0]) / math.log(sizes[-1] / sizes[0]) for n in sizes]
        times = {m: [float(data[m, n][metric]) for n in sizes] for m in MODES}
        speedups = {m: [a / b for a, b in zip(times["serial"], times[m])] for m in MODES}
        for panel, (values, base, unit) in enumerate(((times, 10, "ms"), (speedups, 2, "speedup vs serial"))):
            bottom = 250 + panel * 230
            low = math.floor(math.log(min(map(min, values.values())), base))
            high = max(low + 1, math.ceil(math.log(max(map(max, values.values())), base)))
            def y(value):
                return bottom - 145 * (math.log(value, base) - low) / (high - low)

            label(left, bottom - 158, f"{metric[:-3].capitalize()} ({unit})", style="font-weight:bold")
            ticks = set(range(low, high + 1, max(1, math.ceil((high - low) / 5)))) | {high}
            if panel:
                ticks.add(0)  # The 1x serial baseline.
            for tick in sorted(ticks):
                value = base ** tick
                yy = y(value)
                ET.SubElement(svg, "path", d=f"M{left} {yy:.2f}h{width}", stroke="#d4d9dc")
                label(left - 6, yy + 4, f"{value:g}" + ("x" if panel else ""), **{"text-anchor": "end"})
            for mode, samples in values.items():
                points = " ".join(f"{x:.2f},{y(v):.2f}" for x, v in zip(xs, samples))
                ET.SubElement(svg, "polyline", points=points, fill="none", stroke=colors[mode],
                              **{"stroke-width": "2"})
                for x, v in zip(xs, samples):
                    dot = ET.SubElement(svg, "circle", cx=f"{x:.2f}", cy=f"{y(v):.2f}", r="3", fill=colors[mode])
                    ET.SubElement(dot, "title").text = f"{mode}: {v:.3f} {'ms' if not panel else 'x'}"
            for x, n in zip(xs, sizes):
                name = f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:.0f}k"
                label(x, bottom + 21, name, **{"text-anchor": "middle"})

    label(540, 544, "Simulated DNA length (bp) | logarithmic axes", **{"text-anchor": "middle"})
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)


def run_experiment():
    """Reproduce the four-size DNA experiment on a Miyabi MIG compute node."""
    # A fresh build also replaces objects copied from a different CPU architecture.
    subprocess.run(["make", "-B", "-j8", "cuda", "NVCCFLAGS=-std=c++17 -O2 -arch=sm_90"],
                   cwd=ROOT, check=True)
    env = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close")
    flags = ["--bits", "2", "--queries", "2000", "--pattern-length", "8", "--repeats", "1", "--csv"]
    rows = []
    checksums = {}
    for size, mode, workers in configurations(DNA_SIZES, MODES, [8]):
        print(f"Measuring {size:,} bp, {mode}, {workers} CPU thread(s)", flush=True)
        cmd = benchmark_command(ROOT / "build/fm_bench_cuda", (size, mode, workers), flags)
        output = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, universal_newlines=True, check=True)
        batch = list(csv.DictReader(io.StringIO(output.stdout)))
        if len(batch) != 1:
            raise ValueError(f"Expected one result for {size} bp, {mode}")
        row = batch[0]
        config = ("size", "mode", "threads", "bit_width", "queries", "pattern_length", "run", "build_only")
        if tuple(row[k] for k in config) != (str(size), mode, str(workers), "2", "2000", "8", "1", "0"):
            raise ValueError(f"Unexpected benchmark configuration: {row}")
        for metric in METRICS:
            ms = float(row[metric])
            if not (ms > 0 and math.isfinite(ms)):
                raise ValueError(f"Invalid {metric} for {size} bp, {mode}")
        checksum = int(row["checksum"])
        if checksums.setdefault(size, checksum) != checksum:
            raise ValueError(f"Query checksums differ for {size} bp")
        rows.append(row)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results) as tmp:
        table = Path(tmp) / "fm-mig-dna-four-sizes.csv"
        figure = table.with_suffix(".svg")
        with table.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        write_figure(figure, rows)
        for file in (table, figure):
            file.replace(results / file.name)
    print_comparison(rows)
    print(f"Saved the verified CSV and SVG in {results}")


def main():
    if sys.argv[1:] == ["experiment"]:
        run_experiment()
        return
    parser = argparse.ArgumentParser(description=__doc__, epilog=
        "Run 'python3 benchmark.py experiment' for the full four-size Miyabi MIG experiment.")
    parser.add_argument("--sizes", nargs="+", type=positive, default=[100_000, 1_000_000],
                        help="text sizes in bytes (default: 100000 1000000)")
    parser.add_argument("--modes", nargs="+", choices=["serial", "omp", "cuda"],
                        help="default: serial omp; --compare also includes cuda")
    parser.add_argument("--threads", nargs="+", type=positive, default=[1, 4],
                        help="CPU threads for omp and cuda (default: 1 4)")
    parser.add_argument("--repeats", type=positive)
    parser.add_argument("--bits", type=int, choices=range(1, 9))
    parser.add_argument("--queries", type=positive)
    parser.add_argument("--pattern-length", type=positive)
    parser.add_argument("--build-only", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--compare", action="store_true",
                        help="compare stage medians and speedups against one serial thread")
    output.add_argument("--csv", action="store_true", help="write one CSV table to stdout")
    args = parser.parse_args()

    if args.modes is None:
        args.modes = ["serial", "omp", "cuda"] if args.compare else ["serial", "omp"]
    if args.compare and "serial" not in args.modes:
        parser.error("--compare requires serial in --modes for the speedup baseline")
    cuda = "cuda" in args.modes
    binary = Path(__file__).resolve().parent / "build" / ("fm_bench_cuda" if cuda else "fm_bench")
    if not binary.is_file():
        parser.exit(1, f"Build {binary.name} first with {'make cuda' if cuda else 'make'}.\n")

    common = []
    for name in ("repeats", "bits", "queries", "pattern_length"):
        value = getattr(args, name)
        if value is not None:
            common.extend(["--" + name.replace("_", "-"), str(value)])
    if args.build_only:
        common.append("--build-only")
    if args.csv or args.compare:
        common.append("--csv")

    rows = []
    for config in configurations(args.sizes, args.modes, args.threads):
        command = benchmark_command(binary, config, common)
        result = subprocess.run(command, stdout=subprocess.PIPE if args.compare else None,
                                universal_newlines=True)
        if result.returncode:
            parser.exit(1, f"Benchmark failed for size={config[0]}, mode={config[1]}, threads={config[2]}.\n")
        if args.compare:
            rows.extend(csv.DictReader(io.StringIO(result.stdout)))
        if args.csv and "--no-header" not in common:
            common.append("--no-header")

    if args.compare:
        print_comparison(rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Error: {error}")
