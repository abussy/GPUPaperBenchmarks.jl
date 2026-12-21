#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "matplotlib",
# ]
# ///
"""Grouped bar plot comparing DFTK (single-node CUDA) SCF+forces timings to QE.

The DFTK side uses the single-node CUDA benchmark
(benchmark_results/CUDA/timings/GPU_1rank_1thread.csv): only the precomputed
`repeat == "avg"` rows are used (re-runs are averaged) and the bar is the sum
of the mode's metrics (e.g. t_scf + t_forces for scf_forces).

The QE side parses every benchmark_results/QE_comp/<system>/pw_perf.out and
uses the total PWSCF WALL time of the run (init + SCF + forces), as reported
in the final timing table:

    PWSCF        :      1.26s CPU      1.74s WALL

The QE pw_perf.in inputs run electron_maxstep = 10 SCF steps and print
forces, matching the DFTK scf_forces benchmark ("10 SCF steps + forces").
Durations in any QE format (12.34s, 2m  3.45s, 1h  2m  3.4s) are handled.

Systems that are not present for both codes are dropped (with a warning).
The plotting code (system labels, legend headroom logic, ...) is imported
from scripts/plot_cpu_vs_gpu.py (the script directory is on sys.path when
run as a script), so the figure matches the other comparison plots.

Run with:
    uv run scripts/plot_dftk_cuda_vs_qe.py
    uv run scripts/plot_dftk_cuda_vs_qe.py --mode scf_forces --yscale log

Output: plots/dftk_cuda_vs_qe_<mode>.pdf and plots/dftk_cuda_vs_qe_<mode>.dat
(the .dat lists, per architecture and system, the data source and total time,
plus the QE/DFTK speedup per system)
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from plot_cpu_vs_gpu import (
    MODE_METRICS,
    MODE_YLABELS,
    OUTPUT_DIR,
    RESULTS_DIR,
    SYSTEM_LABELS,
    add_legend,
    load_avg_timings,
)

# --- Configuration -----------------------------------------------------------

OUTPUT_NAME = "dftk_cuda_vs_qe"    # saved as plots/<OUTPUT_NAME>_<mode>.pdf
DEFAULT_MODE = "scf_forces"        # a key of MODE_METRICS
DEFAULT_YSCALE = "linear"          # y-axis scaling: "linear" or "log"

# Single-node CUDA DFTK timings ("1rank" = one GPU on one node).
DFTK_CUDA_CSV = RESULTS_DIR / "CUDA" / "timings" / "GPU_1rank_1thread.csv"

# One pw_perf.out per benchmark system: QE_comp/<system>/pw_perf.out.
QE_COMP_DIR = RESULTS_DIR / "QE_comp"

ARCH_COLORS = {
    "DFTK": "#76B900",   # NVIDIA green, as in the other figures
    "QE": "#4C72B0",            # muted blue
}

# The final PWSCF entry of the QE timing table, e.g.
#     PWSCF        :      1.26s CPU      1.74s WALL
PWSCF_LINE_RE = re.compile(
    r"^\s*PWSCF\s*:\s*(?P<cpu>.*?)\s+CPU\s+(?P<wall>.*?)\s+WALL\s*$",
    re.MULTILINE,
)

# QE clock values: "12.34s", "2m  3.45s", "1h  2m  3.4s", ...
QE_DURATION_RE = re.compile(
    r"^(?:(?P<hours>\d+)\s*h\s*)?(?:(?P<minutes>\d+)\s*m\s*)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)\s*s)?$"
)


# --- QE data loading ---------------------------------------------------------


def parse_qe_seconds(duration: str) -> float:
    """Parse a QE clock value ('12.34s', '2m  3.45s', '1h  2m  3.4s') to seconds."""
    match = QE_DURATION_RE.match(duration.strip())
    if match is None:
        raise ValueError(f"Cannot parse QE duration {duration!r}")
    parts = {key: float(value) if value else 0.0
             for key, value in match.groupdict().items()}
    return 3600 * parts["hours"] + 60 * parts["minutes"] + parts["seconds"]


def load_qe_walltimes(qe_comp_dir: Path) -> pd.Series:
    """Total PWSCF WALL time (s) per system from QE_comp/<system>/pw_perf.out.

    Several PWSCF entries for the same system (re-runs) are averaged, as for
    the DFTK timings.
    """
    out_files = sorted(qe_comp_dir.glob("*/pw_perf.out"))
    if not out_files:
        raise FileNotFoundError(f"No QE pw_perf.out files found in {qe_comp_dir}")

    walltimes: dict[str, list[float]] = {}
    for f in out_files:
        system = f.parent.name
        walls = [parse_qe_seconds(m.group("wall"))
                 for m in PWSCF_LINE_RE.finditer(f.read_text(errors="replace"))]
        if not walls:
            print(f"WARNING: QE: no PWSCF WALL timing found in {f}; "
                  f"skipping system {system}")
            continue
        if len(walls) > 1:
            print(f"WARNING: QE: {len(walls)} PWSCF timings in {f}; "
                  f"they are averaged together")
        walltimes.setdefault(system, []).extend(walls)

    if not walltimes:
        raise FileNotFoundError(f"No PWSCF WALL timings found in {qe_comp_dir}")

    result = pd.Series({system: np.mean(walls)
                        for system, walls in walltimes.items()},
                       name="t_pwscf_wall")
    print(f"  QE: {len(result)} systems from {len(out_files)} file(s)")
    return result


# --- Data collection ---------------------------------------------------------


def collect_data(mode: str) -> pd.DataFrame:
    """Return the (system x [architecture, metric]) data with MultiIndex
    columns, keeping only systems present for both codes."""
    metrics = list(MODE_METRICS[mode])
    print("Loading timings:")
    dftk = load_avg_timings("DFTK", DFTK_CUDA_CSV, metrics)
    dftk.columns = pd.MultiIndex.from_product([["DFTK"], dftk.columns],
                                              names=("arch", "metric"))
    qe = load_qe_walltimes(QE_COMP_DIR).to_frame()
    qe.columns = pd.MultiIndex.from_product([["QE"], qe.columns],
                                            names=("arch", "metric"))
    data = pd.concat([dftk, qe], axis=1).sort_index()

    missing = data.isna().any(axis=1)
    if missing.any():
        print(f"WARNING: dropping systems missing in some architecture: "
              f"{list(data.index[missing])}")
        data = data[~missing]
    return data


def mode_totals(data: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Bar values for `mode` (system x architecture): the sum of the DFTK
    metrics and the QE PWSCF wall time (QE reports no SCF/forces breakdown).
    """
    metric_level = data.columns.get_level_values("metric")
    components = data[data.columns[metric_level.isin(MODE_METRICS[mode])]]
    return pd.DataFrame({
        "DFTK": components["DFTK"].sum(axis=1, min_count=1),
        "QE": data[("QE", "t_pwscf_wall")],
    })


def speedup_vs_baseline(values: pd.DataFrame) -> pd.DataFrame:
    """QE time / DFTK time per system (>1: DFTK is faster than QE)."""
    if "QE" not in values.columns:
        raise ValueError("speedup needs a 'QE' column")
    return values.rdiv(values["QE"], axis=0)


# --- Plotting ----------------------------------------------------------------


def draw_grouped_bars(ax, values, archs, x, width) -> None:
    """One bar per (system, architecture)."""
    n_arch = len(archs)
    for i, arch in enumerate(archs):
        offset = (i - (n_arch - 1) / 2) * width
        ax.bar(
            x + offset, values[arch], width,
            label=arch, color=ARCH_COLORS[arch], edgecolor="black",
            linewidth=0.3,
        )


def plot_comparison(data: pd.DataFrame, y_scale: str, mode: str) -> plt.Figure:
    """Grouped bar plot: benchmark systems on x, one bar per architecture.

    `data` has MultiIndex columns (architecture, metric); the bar heights are
    the sum of the DFTK metrics selected by `mode` (see MODE_METRICS) and the
    QE PWSCF wall time.
    """
    n_systems = data.shape[0]
    archs = list(data.columns.get_level_values("arch").unique())
    n_arch = len(archs)
    x = np.arange(n_systems)
    width = 0.8 / n_arch

    ylabel = f"{MODE_YLABELS[mode]} (s)"

    values = mode_totals(data, mode)

    fig, ax = plt.subplots(figsize=(max(10, 0.75 * n_systems), 6.0))

    draw_grouped_bars(ax, values, archs, x, width)

    ax.set_yscale(y_scale)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [SYSTEM_LABELS.get(system, system) for system in data.index])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    # Shift x tick labels a tiny bit to the right (screen-space points).
    shift = mtransforms.ScaledTranslation(3 / 72, 0, fig.dpi_scale_trans)
    for tick_label in ax.get_xticklabels():
        tick_label.set_transform(tick_label.get_transform() + shift)
    ax.yaxis.grid(True, which="both", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    # Legend last, on the final layout, so the headroom computation
    # measures the finished figure.
    add_legend(ax, n_arch)
    return fig


def write_dat(path: Path, mode: str, totals: pd.DataFrame) -> None:
    """Write a whitespace-aligned table listing, per architecture and system,
    the data source and the total time, plus the QE/DFTK speedup per system.
    """
    metrics_label = " + ".join(MODE_METRICS[mode])
    lines = [
        "# DFTK vs QE timings per system",
        f"# mode: {mode} (DFTK = sum of {metrics_label}; "
        f"QE = total PWSCF WALL time)",
        f"# {'architecture':<12} {'system':<24} {'source':<40} {'total_s':>10}",
    ]
    for arch in totals.columns:
        for system in totals.index:
            source = (f"QE_comp/{system}/pw_perf.out" if arch == "QE"
                      else str(DFTK_CUDA_CSV.relative_to(RESULTS_DIR)))
            total = totals.at[system, arch]
            total_str = "-" if pd.isna(total) else f"{total:.3f}"
            lines.append(f"{arch:<12} {system:<24} {source:<40} {total_str:>10}")

    ratios = speedup_vs_baseline(totals)["DFTK"]
    lines += [
        "",
        "# speedup QE / DFTK per system (>1: DFTK is faster)",
        f"# {'system':<24} {'qe/dftk':>10}",
    ]
    for system, ratio in ratios.items():
        ratio_str = "-" if pd.isna(ratio) else f"{ratio:.2f}"
        lines.append(f"{system:<24} {ratio_str:>10}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=tuple(MODE_METRICS), default=DEFAULT_MODE,
                        help="DFTK timings to plot: SCF, forces, or their sum "
                             f"(default: {DEFAULT_MODE})")
    parser.add_argument("--yscale", choices=("log", "linear"), default=DEFAULT_YSCALE,
                        help=f"y-axis scaling (default: {DEFAULT_YSCALE})")
    args = parser.parse_args()

    if args.mode != "scf_forces":
        print("WARNING: QE reports only the total PWSCF WALL time (init + SCF "
              "+ forces); the QE bar is the same for every mode, so modes "
              "other than scf_forces are not an apples-to-apples comparison")

    data = collect_data(args.mode)
    n_arch = len(data.columns.get_level_values("arch").unique())
    totals = mode_totals(data, args.mode)
    print(f"\nPlotting {args.mode} for {len(data)} systems x {n_arch} "
          f"architectures ({args.yscale} y-axis):\n{data.to_string()}\n"
          f"\nBar values (s):\n{totals.to_string()}\n"
          f"\nQE / DFTK speedup:\n"
          f"{speedup_vs_baseline(totals).to_string()}\n")

    fig = plot_comparison(data, args.yscale, args.mode)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUTPUT_DIR / f"{OUTPUT_NAME}_{args.mode}.pdf"
    out_dat = OUTPUT_DIR / f"{OUTPUT_NAME}_{args.mode}.dat"
    fig.savefig(out_pdf, bbox_inches="tight")
    write_dat(out_dat, args.mode, totals)
    print(f"Saved {out_pdf}")
    print(f"Saved {out_dat}")


if __name__ == "__main__":
    main()
