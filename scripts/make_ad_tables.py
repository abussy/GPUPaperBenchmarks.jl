#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""Generate LaTeX/Markdown timing tables for the AD benchmark logs.

Reads the raw DFTK logs in benchmark_results/ad_data and writes, for each
benchmark series (band-gap tuning and lattice-parameter sensitivity), a table
with one row per run (1 CPU thread, 12 CPU threads, AMD GPU, NVIDIA GPU) and
one column for the response solve, one for the remaining time (dominated by
the self-consistent field), and one for their sum.

Time accounting
---------------
Every run resets the DFTK timer right before the timed section, so the
"Tot / % measured" entry of the final timer table is the wall time of the
timed run and is used as the total. The response time is the
`solve_ΩplusK_split` entry of the same timer table; the SCF row is the
remainder, i.e. total minus response, so the two add up to the total. The
"@time" line in the log is only used as a cross-check.

The 1-thread band-gap run was interrupted and has no timer table. Its times
are estimated from the completed blocks in the log: the SCF iteration tables
and the response tables print the wall time of every iteration, so summing
them gives the cost of each completed SCF/response solve. The estimate scales
the complete 12-thread result by the measured 1-thread/12-thread slowdown,
computed separately for SCF and response solves. Estimated values are marked
with a star.

Run with:
    uv run scripts/make_ad_tables.py

Output: plots/ad_bgap_table.tex, plots/ad_deriv_table.tex, plots/ad_tables.md

The LaTeX tables span the width of one text column: runs are rows, and each
metric (SCF, Response, Total) gets two columns — the right-aligned time and
its speedup (blank for the reference run). tabular* with
\\extracolsep{\\fill} stretches the table to \\columnwidth, with the
stretchable glue kept out of the time-to-speedup gap.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmark_results" / "ad_data"
OUTPUT_DIR = REPO_ROOT / "plots"

# --- Configuration -----------------------------------------------------------

UNITS = "s"              # "s" for seconds, "h" for hours
HOUR_DECIMALS = 2        # only used when UNITS == "h"
ESTIMATE_MARK = r"$^{*}$"
INCLUDE_TOTAL_ROW = True
# Font size of the LaTeX tables (footnotesize keeps the two-column-per-entry
# layout inside a two-column article's \columnwidth).
LATEX_FONT = r"\footnotesize"
# Fixed space between a time and its speedup. The \fill glue that stretches
# the table to \columnwidth is confined to the boundaries between runs/metrics
# so that it does not widen this gap.
SPEEDUP_GAP = "2pt"

# (key, column label, filename template)
RUNS = [
    ("cpu_1thread", r"CPU", "{series}_cpu_1rank_1thread.out"),
    ("cpu_12thread", r"CPU (threads)", "{series}_cpu_1rank_12thread.out"),
    ("amd", r"AMDGPU", "{series}_amd.out"),
    ("cuda", r"CUDA", "{series}_cuda.out"),
]

# Run whose time is the baseline for the speedups shown in parentheses; the
# long description is used in the caption because the row labels are short.
REFERENCE_RUN = "cpu_1thread"
REFERENCE_DESCRIPTION = "1 CPU thread"

# One entry per benchmark series: the log filename prefix, the output basename,
# the LaTeX label, the caption, and the runs that must be estimated (mapping
# each interrupted run to the complete run used as reference).
SERIES = [
    {
        "series": "bgap",
        "output": "ad_bgap_table",
        "label": "tab:ad-bgap",
        # The NVIDIA-GPU log of this series is named "bgap_gpu.out".
        "run_files": {"cuda": "{series}_gpu.out"},
        "caption": (
            "Band-gap tuning: BFGS optimization of the band gap of "
            "Cs$_2$InAgCl$_6$ (40 atoms, $E_{\\mathrm{cut}} = 30$~Ha, "
            "$\\Gamma$-point only, 6 SCF and 6 response solves). "
            "Response is the adjoint linear solve; SCF is the remainder."
        ),
        # Appended only while the run is estimated; the placeholders are
        # filled with the progress read from the interrupted log.
        "estimate_note": (
            "Values marked $^{*}$ are estimated from the interrupted "
            "1-thread run (@SCF_DONE@ of @SCF_TOTAL@ SCF and @RESP_DONE@ of "
            "@RESP_TOTAL@ response solves completed) by scaling the "
            "12-thread result with the measured 1- vs 12-thread slowdown."
        ),
        # Fallback when a log has no timer table: run -> complete run used as
        # reference. Ignored automatically once the log contains a timer.
        "estimated": {"cpu_1thread": "cpu_12thread"},
    },
    {
        "series": "deriv",
        "output": "ad_deriv_table",
        "label": "tab:ad-deriv",
        "caption": (
            "Lattice-parameter sensitivity: derivative of the equilibrium "
            "lattice constant of Cs$_2$InAgCl$_6$ with respect to the PBE "
            "parameters $\\mu$ and $\\beta$ (one SCF and one response solve). "
            "Response is the adjoint linear solve; SCF is the remainder."
        ),
        "estimated": {},
    },
]

# --- Log parsing -------------------------------------------------------------

# Duration suffixes used by DFTK's timer and by its per-iteration tables.
TIME_UNITS = {"ns": 1e-9, "μs": 1e-6, "ms": 1e-3,
              "s": 1.0, "m": 60.0, "h": 3600.0}

TOTAL_RE = re.compile(r"Tot / % measured:\s*([0-9.]+)(ns|μs|ms|s|m|h)\s*/")
RESPONSE_RE = re.compile(
    r"^\s*solve_ΩplusK_split\s+\d+\s+([0-9.]+)(ns|μs|ms|s|m|h)\s")
WALL_RE = re.compile(r"^\s*(\d+(?:\.\d+)?) seconds \(")
# The last token of a table row is a duration ("52.3s", "85.6ms", "1.29h");
# it may be followed by a comment column ("Non-interacting", "Restart").
DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)(ns|μs|ms|s|m|h)(?:\s+\S.*)?$")
# Lines inside a table that are not data rows.
TABLE_NOISE_RE = re.compile(r"^(Iter\b|----|\[ Info:|---+ )")


def _duration(line: str) -> float | None:
    """Wall time printed at the end of a table row, in seconds."""
    match = DURATION_RE.search(line.strip())
    if not match:
        return None
    return float(match.group(1)) * TIME_UNITS[match.group(2)]


def _seconds(value: str, unit: str) -> float:
    return float(value) * TIME_UNITS[unit]


@dataclass
class Block:
    """One SCF iteration table or one response-solve table."""

    start: int                 # 0-based line index of the table header
    times: list[float] = field(default_factory=list)
    terminated_by: str = "eof"

    @property
    def seconds(self) -> float:
        return sum(self.times)

    @property
    def complete(self) -> bool:
        # A block interrupted by the end of the log is truncated.
        return self.terminated_by != "eof"


def parse_blocks(lines: list[str]) -> tuple[list[Block], list[Block]]:
    """Split a DFTK log into SCF and response tables, summing their Δtime."""
    scf: list[Block] = []
    responses: list[Block] = []
    current: Block | None = None
    kind = ""

    def flush(reason: str) -> None:
        nonlocal current, kind
        if current is not None:
            current.terminated_by = reason
            (scf if kind == "scf" else responses).append(current)
        current, kind = None, ""

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("n     Energy"):
            flush("scf")
            current, kind = Block(index), "scf"
            continue
        if stripped.startswith("Solving response problem"):
            flush("response")
            current, kind = Block(index), "resp"
            continue
        if current is None:
            continue
        duration = _duration(line)
        if duration is not None:
            current.times.append(duration)
        elif stripped and not (set(stripped) <= set("- ")
                               or TABLE_NOISE_RE.match(stripped)):
            flush("other")
    flush("eof")
    return scf, responses


def read_timer(lines: list[str]) -> tuple[float | None, float | None]:
    """Total and response-solve time of the last DFTK timer table."""
    total = response = None
    for line in lines:
        match = TOTAL_RE.search(line)
        if match:
            total = _seconds(*match.groups())
        match = RESPONSE_RE.match(line)
        if match:
            response = _seconds(*match.groups())
    return total, response


def read_wall_time(lines: list[str]) -> float | None:
    """Wall time of the timed section from the "@time" output line."""
    wall = None
    for line in lines:
        match = WALL_RE.match(line)
        if match:
            wall = float(match.group(1))
    return wall


# --- Time accounting ---------------------------------------------------------


@dataclass
class RunTimes:
    label: str
    total: float
    response: float
    rest: float
    estimated: bool = False
    diagnostics: list[str] = field(default_factory=list)
    # (done, total) for SCF and response solves, when estimated.
    partial: tuple[int, int, int, int] | None = None


def complete_run(label: str, lines: list[str]) -> RunTimes:
    """Times of a run that produced a full DFTK timer table."""
    total, response = read_timer(lines)
    if total is None:
        raise ValueError(f"{label}: no 'Tot / % measured' entry in the timer")
    if response is None:
        raise ValueError(f"{label}: no solve_ΩplusK_split entry in the timer")
    wall = read_wall_time(lines)
    if wall is not None and abs(wall - total) / total > 0.02:
        print(f"WARNING: {label}: timer total {total:.0f}s and @time total "
              f"{wall:.0f}s differ by more than 2%; using timer")
    return RunTimes(label, total, response, total - response)


def last_run_lines(lines: list[str]) -> list[str]:
    """Keep only the last run of a log that may have output appended to it.

    Every script invocation starts with DFTK.setup_threading() printing
    "Threading setup", so the last such line marks the start of the most
    recent run.
    """
    starts = [i for i, line in enumerate(lines) if "Threading setup" in line]
    return lines if not starts else lines[starts[-1]:]


def estimate_run(label: str, lines: list[str], reference_label: str,
                 reference: RunTimes, reference_lines: list[str]) -> RunTimes:
    """Estimate an interrupted run from its completed SCF/response blocks.

    The run is compared block by block with a complete reference run: the
    ratio of the time spent on the completed SCF (response) solves gives the
    slowdown, which is applied to the reference's SCF (response) time.
    """
    partial_scf, partial_resp = parse_blocks(last_run_lines(lines))
    ref_scf, ref_resp = parse_blocks(last_run_lines(reference_lines))

    # Drop the warm-up call, which runs before the timer reset and is common
    # to every log (one SCF and one response solve).
    partial_scf, partial_resp = partial_scf[1:], partial_resp[1:]
    ref_scf, ref_resp = ref_scf[1:], ref_resp[1:]

    done_scf = [block for block in partial_scf if block.complete]
    done_resp = [block for block in partial_resp if block.complete]
    if not done_scf or not done_resp:
        raise ValueError(f"{label}: not enough completed blocks to estimate")
    if len(done_scf) > len(ref_scf) or len(done_resp) > len(ref_resp):
        raise ValueError(f"{label}: more blocks than in the reference run")

    ratio_scf = (sum(b.seconds for b in done_scf)
                 / sum(b.seconds for b in ref_scf[:len(done_scf)]))
    ratio_resp = (sum(b.seconds for b in done_resp)
                  / sum(b.seconds for b in ref_resp[:len(done_resp)]))

    elapsed = (sum(b.seconds for b in partial_scf)
               + sum(b.seconds for b in partial_resp))
    total = (reference.response * ratio_resp
             + reference.rest * ratio_scf)

    diagnostics = [
        f"partial run: {len(done_scf)}/{len(ref_scf)} SCF and "
        f"{len(done_resp)}/{len(ref_resp)} response solves complete "
        f"({elapsed / 3600:.2f} h elapsed)",
        f"slowdown vs {reference_label}: SCF {ratio_scf:.2f}x, "
        f"response {ratio_resp:.2f}x",
    ]
    return RunTimes(label, total, reference.response * ratio_resp,
                    reference.rest * ratio_scf, estimated=True,
                    diagnostics=diagnostics,
                    partial=(len(done_scf), len(ref_scf),
                             len(done_resp), len(ref_resp)))


# --- Output ------------------------------------------------------------------


def format_value(value: float) -> tuple[str, str]:
    """(LaTeX, Markdown) representation of a time."""
    if UNITS == "h":
        text = f"{value / 3600:.{HOUR_DECIMALS}f}"
        return text, text
    latex = f"{value:,.0f}".replace(",", r"\,")
    return latex, f"{value:,.0f}"


def row_value(run: RunTimes, label: str) -> float:
    return {"Response": run.response, "SCF": run.rest, "Total": run.total}[label]


def format_speedup(value: float) -> str:
    """Speedups are printed as whole numbers ("7", "139")."""
    return f"{value:.0f}"


def format_run_label(label: str, estimated: bool) -> str:
    """Typeset a run label, marking an estimated row with a star."""
    text = label + (ESTIMATE_MARK if estimated else "")
    return ("\\begin{tabular}[c]{@{}l@{}}"
            f"{text}"
            "\\end{tabular}")


def write_latex(path: Path, spec: dict, header: list[str],
                rows: list[tuple[str, list[RunTimes]]],
                reference_index: int, base_caption: str) -> None:
    """Write a table that spans the width of one text column.

    Runs are rows and each metric (SCF, Response, Total) gets two columns:
    the time, right-aligned so that the last digit lines up, and the speedup
    next to it (blank for the reference run). tabular* with \\extracolsep
    stretches the table to \\columnwidth; the stretchable glue is put only at
    the boundaries between columns of different metrics, so the time-to-
    speedup gap stays at the fixed SPEEDUP_GAP.
    """
    unit = "hours" if UNITS == "h" else "seconds"
    caption = (f"{base_caption} Speedups in parentheses are relative to "
               f"the {REFERENCE_DESCRIPTION} result. Times are in {unit}.")
    metrics = [label for label, _ in rows]
    fill = r"@{\extracolsep{\fill}}"
    gap = "@{\\extracolsep{0pt}\\hspace{" + SPEEDUP_GAP + "}}"
    columns = "@{}l" + "".join(fill + "r" + gap + "l"
                               for _ in metrics) + "@{}"
    lines = [
        f"% Generated by scripts/make_ad_tables.py from {DATA_DIR.name}/ "
        f"-- edit the script rather than this file.",
        "% Spans the width of one text column (table + tabular* at "
        "\\columnwidth).",
        "% Self-contained: needs no packages. If booktabs is loaded its rules",
        "% are used, otherwise the rules fall back to plain \\hline.",
        "\\providecommand{\\toprule}{\\hline}",
        "\\providecommand{\\midrule}{\\hline}",
        "\\providecommand{\\bottomrule}{\\hline}",
        "\\begin{table}[tbp]",
        "\\centering",
        "\\setlength{\\tabcolsep}{2pt}",
        f"\\caption{{{caption}}}",
        f"\\label{{{spec['label']}}}",
        LATEX_FONT,
        f"\\begin{{tabular*}}{{\\columnwidth}}{{{columns}}}",
        "\\toprule",
        " & ".join([""] + [f"\\multicolumn{{2}}{{c}}{{{m}}}" for m in metrics])
        + " \\\\",
        "\\midrule",
    ]
    for index, label in enumerate(header):
        estimated = rows[0][1][index].estimated
        cells: list[str] = []
        for metric, values in rows:
            value = row_value(values[index], metric)
            cells.append(format_value(value)[0])
            speedup = ""
            if index != reference_index:
                ratio = row_value(values[reference_index], metric) / value
                speedup = f"({format_speedup(ratio)}$\\times$)"
            cells.append(speedup)
        lines.append(" & ".join([format_run_label(label, estimated)] + cells)
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_markdown(path: Path, header: list[str], unit: str,
                   tables: list[tuple[str, list[tuple[str, list[RunTimes]]]]],
                   reference_index: int) -> None:
    # The asterisk explanation is only shown while a run is estimated.
    estimated = any(run.estimated
                    for _, metric_rows in tables
                    for _, runs in metric_rows for run in runs)
    note = ("An asterisk (*) marks an estimated run. " if estimated else "")
    lines = [f"# AD benchmark timings (unit: {unit})", "",
             f"{note}Speedups in parentheses are relative "
             f"to the {REFERENCE_DESCRIPTION} result.", ""]
    for caption, rows in tables:
        metrics = [label for label, _ in rows]
        lines += [caption, ""]
        lines.append("| | " + " | ".join(metrics) + " |")
        lines.append("|:--|" + "|".join(["---:"] * len(metrics)) + "|")
        for index, label in enumerate(header):
            estimated = rows[0][1][index].estimated
            mark = "*" if estimated else ""
            cells: list[str] = []
            for metric, values in rows:
                value = row_value(values[index], metric)
                cell = format_value(value)[1]
                if index != reference_index:
                    ratio = row_value(values[reference_index], metric) / value
                    cell += f" ({format_speedup(ratio)}×)"
                cells.append(cell)
            lines.append(f"| {label}{mark} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global UNITS, HOUR_DECIMALS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--units", choices=("s", "h"), default=UNITS,
                        help="time unit of the table (default: %(default)s)")
    parser.add_argument("--decimals", type=int, default=HOUR_DECIMALS,
                        help="decimals used with --units h (default: %(default)s)")
    args = parser.parse_args()

    UNITS, HOUR_DECIMALS = args.units, args.decimals

    header = [label for _, label, _ in RUNS]
    reference_index = [key for key, _, _ in RUNS].index(REFERENCE_RUN)
    tables = []
    for spec in SERIES:
        results: dict[str, RunTimes] = {}
        logs: dict[str, list[str]] = {}
        for key, label, template in RUNS:
            template = spec.get("run_files", {}).get(key, template)
            path = DATA_DIR / template.format(series=spec["series"])
            if not path.exists():
                raise FileNotFoundError(path)
            logs[key] = path.read_text(encoding="utf-8").splitlines()

        # Complete runs first, so the reference for an estimate is available.
        # A run counts as complete when its log contains a DFTK timer table;
        # this way a longer/finished replacement log is picked up
        # automatically, even if the series still lists the run as estimated.
        for key, label, _ in RUNS:
            total, response = read_timer(logs[key])
            if total is not None and response is not None:
                results[key] = complete_run(label, logs[key])

        for key, label, _ in RUNS:
            if key in results:
                continue
            if key not in spec["estimated"]:
                raise ValueError(
                    f"{spec['series']}/{label}: no timer table in the log and "
                    f"no reference run configured to estimate it")
            ref_key = spec["estimated"][key]
            if ref_key not in results:
                raise ValueError(
                    f"{spec['series']}/{label}: reference run {ref_key} did "
                    f"not produce a timer table")
            reference_label = next(lbl for k, lbl, _ in RUNS if k == ref_key)
            results[key] = estimate_run(label, logs[key], reference_label,
                                        results[ref_key], logs[ref_key])

        print(f"\n=== {spec['series']} ===")
        for key, label, _ in RUNS:
            run = results[key]
            mark = " (estimated)" if run.estimated else ""
            print(f"{label:15s} total {run.total / 3600:8.2f} h   "
                  f"response {run.response / 3600:7.2f} h   "
                  f"scf {run.rest / 3600:7.2f} h{mark}")
            for line in run.diagnostics:
                print("  " + line)

        rows = [("SCF", [results[k] for k, _, _ in RUNS]),
                ("Response", [results[k] for k, _, _ in RUNS])]
        if INCLUDE_TOTAL_ROW:
            rows.append(("Total", [results[k] for k, _, _ in RUNS]))

        caption = spec["caption"]
        for key in spec["estimated"]:
            run = results.get(key)
            if run is None or not run.estimated:
                continue
            note = spec.get("estimate_note", "")
            if run.partial is not None:
                scf_done, scf_total, resp_done, resp_total = run.partial
                note = (note
                        .replace("@SCF_DONE@", str(scf_done))
                        .replace("@SCF_TOTAL@", str(scf_total))
                        .replace("@RESP_DONE@", str(resp_done))
                        .replace("@RESP_TOTAL@", str(resp_total)))
            if note:
                caption = f"{caption} {note}"
        tables.append((caption, rows))

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_tex = OUTPUT_DIR / f"{spec['output']}.tex"
        write_latex(out_tex, spec, header, rows, reference_index, caption)
        print(f"Saved {out_tex}")

    out_md = OUTPUT_DIR / "ad_tables.md"
    write_markdown(out_md, header, "h" if UNITS == "h" else "s",
                   tables, reference_index)
    print(f"Saved {out_md}")


if __name__ == "__main__":
    main()
