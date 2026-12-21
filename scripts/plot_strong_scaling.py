#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "matplotlib",
# ]
# ///
"""Scatter plot of strong-scaling runtimes: CPU vs CUDA against MPI ranks.

Reads the raw DFTK outputs in benchmark_results/strong_scaling/:

  * cpu_strong_scaling_<N>rank_<T>thread.out   (T = 1 or 12 threads per rank)
  * gpu_strong_scaling_<N>rank.out

Each MPI rank prints the same final `Avg time` line (the `@timed` wall time
of the benchmark calculation, in seconds); the values of all ranks of a file
are averaged into one data point.

The plot shows three series of scattered markers (CPU 1 thread, CPU
12 threads, CUDA (H100)) with the number of MPI ranks on the x axis and the
average runtime on the y axis, both on log scales. Each series is accompanied by a
dashed ideal-scaling line in its color, anchored at its smallest rank count
(runtime inversely proportional to the number of ranks).

Run with:
    uv run scripts/plot_strong_scaling.py
(any Python >= 3.10 with numpy + matplotlib installed works as well)

Output: plots/strong_scaling.pdf
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# --- Configuration -----------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmark_results" / "strong_scaling"
OUTPUT_DIR = REPO_ROOT / "plots"

OUTPUT_NAME = "strong_scaling"       # saved as plots/<OUTPUT_NAME>.pdf
X_SCALE = "log"                      # x-axis scaling: "log" or "linear"
Y_SCALE = "log"                      # y-axis scaling: "log" or "linear"
Y_MAX = 3e5                          # upper y-axis limit (None: autoscale);
                                     # kept high enough that the legend box
                                     # does not cover any data

# Font sizes, identical to the other plotting scripts, so the text of all
# figures matches when scaled to the paper's full text width (~7 in).
plt.rcParams.update({
    "font.size": 15,        # base size (e.g. log-axis offset text)
    "axes.labelsize": 16,   # axis labels
    "xtick.labelsize": 13,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,  # 1 pt smaller than the other plots
})

# One entry per plotted series: (label, filename regex, color, marker).
# The regex must capture the number of ranks from the file name.
SERIES = [
    ("CPU (1 thread)",
     re.compile(r"^cpu_strong_scaling_(\d+)rank_1thread\.out$"),
     "#4C72B0", "o"),                  # muted blue
    ("CPU (12 threads)",
     re.compile(r"^cpu_strong_scaling_(\d+)rank_12thread\.out$"),
     "#DD8452", "s"),                  # muted orange
    ("CUDA (H100)",
     re.compile(r"^gpu_strong_scaling_(\d+)rank\.out$"),
     "#76B900", "^"),                  # NVIDIA green
]

# Matches the number in `("Avg time = ", avg_time) = ("Avg time = ", 48894.83)`;
# the first occurrence on the line is the variable name, not a number.
AVG_TIME_RE = re.compile(r'"Avg time = ", ([0-9.]+(?:[eE][+-]?\d+)?)\)')

# --- Data loading ------------------------------------------------------------


def parse_out_file(path: Path) -> tuple[int, float]:
    """Return (n_ranks, avg_time) for one strong-scaling output file.

    Every MPI rank prints the same `Avg time` line (total `@timed` wall time
    of the benchmark calculation, in seconds); their mean is used.
    """
    rank_match = re.search(r"(\d+)rank", path.name)
    if rank_match is None:
        raise ValueError(f"Cannot parse number of ranks from {path.name}")

    values = [float(v) for v in AVG_TIME_RE.findall(path.read_text())]
    if not values:
        raise ValueError(f"No 'Avg time' line found in {path}")

    return int(rank_match.group(1)), float(np.mean(values))


def collect_data() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Series label -> (ranks, avg runtimes), sorted by rank count."""
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    files = sorted(RESULTS_DIR.glob("*.out"))
    if not files:
        raise FileNotFoundError(f"No .out files found in {RESULTS_DIR}")

    for label, pattern, _, _ in SERIES:
        points: dict[int, float] = {}
        for path in files:
            match = pattern.match(path.name)
            if match is None:
                continue
            ranks, avg_time = parse_out_file(path)
            if ranks in points:
                print(f"WARNING: {label}: duplicate file for {ranks} ranks, "
                      f"keeping {points[ranks]:.1f} s, ignoring {path.name}")
                continue
            points[ranks] = avg_time
        if not points:
            print(f"WARNING: no data files found for series {label!r}")
            continue

        ranks = np.array(sorted(points))
        data[label] = (ranks, np.array([points[r] for r in ranks]))

    if not data:
        raise ValueError("No series could be loaded; nothing to plot")
    return data


# --- Plotting ----------------------------------------------------------------


def plot_strong_scaling(data: dict[str, tuple[np.ndarray, np.ndarray]],
                        x_scale: str, y_scale: str,
                        y_max: float | None = Y_MAX) -> plt.Figure:
    """Log-log scatter of average runtime against the number of MPI ranks."""
    fig, ax = plt.subplots(figsize=(7.0, 5.0))

    for label, _, color, marker in SERIES:
        if label not in data:
            continue
        ranks, times = data[label]
        ax.scatter(ranks, times, label=label, color=color, marker=marker,
                   s=80, edgecolor="black", linewidth=0.5, zorder=3)
        # Ideal strong scaling anchored at the first (smallest) rank count:
        # the runtime is inversely proportional to the number of ranks, i.e.
        # a straight line of slope -1 on log-log axes.
        ax.plot(ranks, times[0] * ranks[0] / ranks, linestyle="--",
                color=color, linewidth=1.5, zorder=2)

    ax.set_xscale(x_scale)
    ax.set_yscale(y_scale)
    if y_max is not None:
        ax.set_ylim(top=y_max)
    all_ranks = np.concatenate([ranks for ranks, _ in data.values()])
    tick_values = sorted(set(all_ranks))
    ax.set_xticks(tick_values)
    if x_scale == "log":
        # Label every rank count (1, 2, 4, ...) instead of only powers of 10.
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Number of MPI ranks", fontsize=17)
    ax.set_ylabel("Runtime for 10 SCF steps (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_axisbelow(True)
    # Single legend entry for all (colored) ideal-scaling lines.
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], linestyle="--", color="gray",
                              linewidth=1.5))
    labels.append("Ideal scaling")
    ax.legend(handles, labels, loc="upper right")

    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xscale", choices=("log", "linear"), default=X_SCALE,
                        help=f"x-axis scaling (default: {X_SCALE})")
    parser.add_argument("--yscale", choices=("log", "linear"), default=Y_SCALE,
                        help=f"y-axis scaling (default: {Y_SCALE})")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"output file (default: plots/{OUTPUT_NAME}.pdf)")
    args = parser.parse_args()

    data = collect_data()
    print("Average runtimes:")
    for label, (ranks, times) in data.items():
        print(f"  {label}: " + ", ".join(f"{r} ranks: {t:.1f} s"
                                         for r, t in zip(ranks, times)))

    fig = plot_strong_scaling(data, args.xscale, args.yscale)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = args.output or OUTPUT_DIR / f"{OUTPUT_NAME}.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
