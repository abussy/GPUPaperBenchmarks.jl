#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "matplotlib",  # imported transitively by plot_cpu_vs_gpu
# ]
# ///
"""Generate LaTeX and Markdown tables comparing single-core vs best parallel
CPU timings (SCF + forces).

Every CSV in benchmark_results/CPU/timings encodes its MPI ranks and CPU
threads in the file name (e.g. mod0_8rank_4thread.csv, cpu_16rank_12thread.csv).
Only the precomputed `repeat == "avg"` rows are used; the same configuration
appearing in several mod files (re-runs) is averaged. Per system the table
shows:

  * the single-core time (1 rank x 1 thread, mod*_1rank_1thread.csv),
  * the fastest parallel time over every other ranks x threads
    configuration, with the speedup against the single-core run in
    parentheses,
  * the ranks x threads configuration that achieved it.

The bar values follow the scf_forces mode (t_scf + t_forces, "10 SCF steps +
forces"), as in the plotting scripts. Systems without single-core or parallel
data are dropped (with a warning). The LaTeX escaping is shared with
scripts/make_systems_table.py and the system labels with
scripts/plot_cpu_vs_gpu.py (the script directory is on sys.path when run as
a script).

Run with:
    uv run scripts/make_cpu_parallel_table.py

Output: plots/cpu_parallel_table.tex (self-contained LaTeX table) and
plots/cpu_parallel_table.md
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Shared with the plotting/table scripts: same labels, same output directory,
# same LaTeX escaping.
from make_systems_table import latex_escape
from plot_cpu_vs_gpu import MODE_METRICS, OUTPUT_DIR, RESULTS_DIR, SYSTEM_LABELS

# --- Configuration -----------------------------------------------------------

OUTPUT_BASENAME = "cpu_parallel_table"   # saved as plots/<OUTPUT_BASENAME>.{tex,md}
MODE = "scf_forces"                      # a key of MODE_METRICS
METRICS = list(MODE_METRICS[MODE])       # summed into the table times

TIMINGS_DIR = RESULTS_DIR / "CPU" / "timings"

# MPI ranks / CPU threads encoded in the timing file names,
# e.g. mod0_8rank_4thread.csv or cpu_16rank_12thread.csv.
CONFIG_RE = re.compile(r"(\d+)rank_(\d+)thread")


# --- Data loading ------------------------------------------------------------


def load_cpu_configs() -> pd.DataFrame:
    """Average scf_forces time per (system, ranks, threads) configuration.

    Within a file only the precomputed `repeat == "avg"` rows are used
    (re-runs of the same system are averaged); the same configuration
    appearing in several mod files is averaged as well.
    """
    files = sorted(TIMINGS_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No timing files found in {TIMINGS_DIR}")

    records = []
    for f in files:
        match = CONFIG_RE.search(f.stem)
        if match is None:
            print(f"WARNING: cannot parse ranks/threads from {f.name}; skipping")
            continue
        ranks, threads = int(match.group(1)), int(match.group(2))

        df = pd.read_csv(f)
        missing = [m for m in METRICS if m not in df.columns]
        if missing:
            print(f"WARNING: {f.name}: missing columns {missing}; skipping")
            continue
        avg = df[df["repeat"].astype(str) == "avg"]
        if avg.empty:
            print(f"WARNING: {f.name}: no 'avg' rows; skipping")
            continue
        for system, group in avg.groupby("system"):
            records.append({"system": system, "ranks": ranks,
                            "threads": threads,
                            "total": group[METRICS].sum(axis=1).mean()})

    if not records:
        raise FileNotFoundError(f"No usable timing files in {TIMINGS_DIR}")

    data = pd.DataFrame(records)
    n_dup = int(data.duplicated(subset=["system", "ranks", "threads"]).sum())
    if n_dup:
        print(f"  {n_dup} duplicate (system, ranks, threads) entries averaged")
    data = (data.groupby(["system", "ranks", "threads"], as_index=False)["total"]
                .mean())
    print(f"Loaded {len(data)} configurations for {data['system'].nunique()} "
          f"systems from {len(files)} file(s)")
    return data


def collect_data() -> pd.DataFrame:
    """One row per system: single-core time, fastest parallel time, and the
    ranks x threads configuration that achieved it.

    Single-core runs are the 1 rank x 1 thread configurations; parallel ones
    are everything else (more than one rank or thread). The fastest parallel
    configuration per system wins (ties: the smaller configuration).
    """
    data = load_cpu_configs()

    single = data[(data["ranks"] == 1) & (data["threads"] == 1)]
    parallel = data[(data["ranks"] > 1) | (data["threads"] > 1)]
    if parallel.empty:
        raise FileNotFoundError("No parallel (ranks > 1 or threads > 1) CPU "
                                f"timings found in {TIMINGS_DIR}")

    single = single.set_index("system")["total"]
    # Fastest parallel configuration per system; sorting first makes ties
    # resolve to the smallest (ranks, threads) configuration.
    parallel = parallel.sort_values(["system", "total", "ranks", "threads"])
    best = (parallel.loc[parallel.groupby("system")["total"].idxmin()]
            .set_index("system"))

    systems = sorted(set(single.index) & set(best.index))
    dropped = sorted((set(single.index) | set(best.index)) - set(systems))
    if dropped:
        print(f"WARNING: dropping systems without single-core or parallel "
              f"data: {dropped}")

    table = pd.DataFrame({
        "single": single.reindex(systems),
        "best": best["total"].reindex(systems),
        "ranks": best["ranks"].reindex(systems),
        "threads": best["threads"].reindex(systems),
    })
    table["speedup"] = table["single"] / table["best"]
    return table


# --- Table assembly ----------------------------------------------------------


def build_rows(table: pd.DataFrame) -> list[dict]:
    """Assemble the table rows (label, single time, best time + speedup,
    winning configuration)."""
    rows = []
    for system, row in table.iterrows():
        rows.append({
            "label": SYSTEM_LABELS.get(system, system),
            "single": f"{row['single']:.1f}",
            "best": f"{row['best']:.1f} ({row['speedup']:.1f}×)",
            "config": f"{int(row['ranks'])} × {int(row['threads'])}",
        })
    return rows


# --- Output: LaTeX -----------------------------------------------------------


def write_latex(path: Path, rows: list[dict]) -> None:
    """Write a booktabs-style table environment.

    Self-contained and class-agnostic (same conventions as
    scripts/make_systems_table.py): no p{...} column types, \\providecommand
    falls back to \\hline when booktabs is not loaded, and table* spans both
    columns in two-column documents.
    """
    lines = [
        "% Generated by scripts/make_cpu_parallel_table.py.",
        "% Self-contained: needs no packages. If booktabs is loaded its rules",
        "% are used, otherwise the rules fall back to plain \\hline.",
        "% table* spans both columns in two-column documents; in one-column",
        "% documents it behaves like a normal table.",
        "\\providecommand{\\toprule}{\\hline}",
        "\\providecommand{\\midrule}{\\hline}",
        "\\providecommand{\\bottomrule}{\\hline}",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\caption{Single-core vs.\\ best parallel CPU timings for 10 SCF "
        "steps + forces. Single CPU is 1 MPI rank $\\times$ 1 thread; the "
        "best parallel time is the fastest of all benchmarked MPI rank "
        "$\\times$ thread configurations, with the speedup against the "
        "single-core run in parentheses. Times in seconds.}",
        "\\label{tab:cpu_parallel}",
        "\\begin{tabular}{lrrl}",
        "\\toprule",
        "System & Single CPU (s) & Best parallel (s) & "
        "MPI ranks $\\times$ threads \\\\",
        "\\midrule",
    ]
    for row in rows:
        cells = [
            latex_escape(row["label"]),
            row["single"],
            latex_escape(row["best"]),
            latex_escape(row["config"]),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Output: Markdown --------------------------------------------------------


def write_markdown(path: Path, rows: list[dict]) -> None:
    """Write a GitHub-flavored Markdown table."""
    lines = [
        "# Single-core vs best parallel CPU timings (10 SCF steps + forces)",
        "",
        "Single CPU = 1 MPI rank × 1 thread. Best parallel = fastest of all "
        "benchmarked rank × thread configurations, speedup against the "
        "single-core run in parentheses. Times in seconds.",
        "",
        "| System | Single CPU (s) | Best parallel (s) | MPI ranks × threads |",
        "|:-------|---------------:|------------------:|:--------------------|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['single']} | {row['best']} | "
            f"{row['config']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    table = collect_data()
    rows = build_rows(table)
    print(f"\n{table.to_string()}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_tex = OUTPUT_DIR / f"{OUTPUT_BASENAME}.tex"
    out_md = OUTPUT_DIR / f"{OUTPUT_BASENAME}.md"
    write_latex(out_tex, rows)
    write_markdown(out_md, rows)
    print(f"Saved {out_tex}")
    print(f"Saved {out_md}")


if __name__ == "__main__":
    main()
