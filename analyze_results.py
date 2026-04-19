"""
analyze_results.py
------------------
Reads dcc_summary.csv produced by dcc_pipeline.py and prints a
structured summary: error class distribution, q-error statistics
broken down by join count, speedup per class, and the ten slowest
baseline queries.

Usage:
    python analyze_results.py --results ./results/dcc_summary.csv
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_csv(path):
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for col in ("baseline_ms", "corrected_ms", "speedup",
                        "max_q_error", "median_q_error",
                        "join_count", "nodes_over_10x", "nodes_over_100x"):
                try:
                    row[col] = float(row[col]) if row[col] not in ("", "None") else None
                except (ValueError, KeyError):
                    row[col] = None
            rows.append(row)
    return rows


def median(values):
    s = sorted(v for v in values if v is not None)
    return s[len(s) // 2] if s else None


def percentile(values, pct):
    s = sorted(v for v in values if v is not None)
    if not s:
        return None
    return s[min(int(len(s) * pct / 100), len(s) - 1)]


def fmt(val, decimals=1, suffix=""):
    return f"{val:.{decimals}f}{suffix}" if val is not None else "—"


def divider(char="─", width=68):
    print(char * width)


def section(title):
    divider()
    print(f"  {title}")
    divider()


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def print_overview(ok, skipped):
    section("OVERVIEW")
    print(f"  Queries completed : {len(ok)}")
    print(f"  Queries skipped   : {len(skipped)}")
    if skipped:
        for r in skipped:
            print(f"    ✗ {r['query']}: {r['status']}")
    print()


def print_class_distribution(ok):
    section("ERROR CLASS DISTRIBUTION")
    by_class = defaultdict(list)
    for r in ok:
        by_class[r["error_class"]].append(r)

    print(f"  {'Class':<28} {'Count':>6}  {'%':>6}")
    print(f"  {'-'*28}  {'-'*6}  {'-'*6}")
    for cls, rows in sorted(by_class.items(), key=lambda x: -len(x[1])):
        pct = 100 * len(rows) / len(ok)
        print(f"  {cls:<28} {len(rows):>6}  {pct:>5.1f}%")
    print()


def print_q_error_stats(ok):
    section("BASELINE Q-ERROR STATISTICS  (max q-error per query)")
    all_q = [r["max_q_error"] for r in ok if r["max_q_error"] is not None]
    if not all_q:
        print("  No data.\n")
        return

    print(f"  Median  : {fmt(median(all_q))}×")
    print(f"  P75     : {fmt(percentile(all_q, 75))}×")
    print(f"  P90     : {fmt(percentile(all_q, 90))}×")
    print(f"  Max     : {fmt(max(all_q))}×")
    print(f"  Queries with max q-error ≥  10× : {sum(1 for q in all_q if q >= 10)}/{len(all_q)}")
    print(f"  Queries with max q-error ≥ 100× : {sum(1 for q in all_q if q >= 100)}/{len(all_q)}")
    print()

    print("  Q-error by join count:")
    buckets = {"0 (no joins)": [], "1–2": [], "3–5": [], "6–10": [], "11+": []}
    for r in ok:
        jc = r["join_count"]
        q  = r["max_q_error"]
        if jc is None or q is None:
            continue
        if jc == 0:
            buckets["0 (no joins)"].append(q)
        elif jc <= 2:
            buckets["1–2"].append(q)
        elif jc <= 5:
            buckets["3–5"].append(q)
        elif jc <= 10:
            buckets["6–10"].append(q)
        else:
            buckets["11+"].append(q)

    print(f"  {'Joins':<12} {'Queries':>8} {'Median q':>10} {'P90 q':>10} {'Max q':>10}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}")
    for label, vals in buckets.items():
        if vals:
            print(f"  {label:<12} {len(vals):>8} "
                  f"{fmt(median(vals)):>10}×  "
                  f"{fmt(percentile(vals, 90)):>10}×  "
                  f"{fmt(max(vals)):>10}×")
    print()


def print_speedup_stats(ok):
    section("CORRECTION SPEEDUP  (corrected vs baseline execution time)")
    corrected = [r for r in ok
                 if r["speedup"] is not None and r["error_class"] != "negligible"]
    if not corrected:
        print("  No corrected results yet.\n")
        return

    by_class = defaultdict(list)
    for r in corrected:
        by_class[r["error_class"]].append(r["speedup"])

    print(f"  {'Class':<28} {'Queries':>8} {'Median':>8} {'Max':>8} {'Improved':>10}")
    print(f"  {'-'*28}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*10}")
    for cls, speedups in sorted(by_class.items()):
        improved = sum(1 for s in speedups if s > 1.05)
        print(f"  {cls:<28} {len(speedups):>8} "
              f"{fmt(median(speedups), 2):>7}×  "
              f"{fmt(max(speedups), 2):>7}×  "
              f"{improved:>7}/{len(speedups)}")

    all_sp   = [r["speedup"] for r in corrected]
    improved = sum(1 for s in all_sp if s > 1.05)
    regressed = sum(1 for s in all_sp if s < 0.95)
    print(f"\n  Overall — improved: {improved}, "
          f"neutral: {len(all_sp)-improved-regressed}, "
          f"regressed: {regressed}")
    print()


def print_top_slow(ok, n=10):
    section(f"TOP {n} SLOWEST QUERIES  (by baseline execution time)")
    ranked = sorted(
        [r for r in ok if r["baseline_ms"] is not None],
        key=lambda r: r["baseline_ms"], reverse=True
    )[:n]

    print(f"  {'Query':<10} {'Class':<25} {'Baseline ms':>12} "
          f"{'Corrected ms':>13} {'Speedup':>8}")
    print(f"  {'-'*10}  {'-'*25}  {'-'*12}  {'-'*13}  {'-'*8}")
    for r in ranked:
        sp = f"{r['speedup']:.2f}×" if r["speedup"] is not None else "—"
        cm = fmt(r["corrected_ms"], 1) if r["corrected_ms"] else "—"
        print(f"  {r['query']:<10} {r['error_class']:<25} "
              f"{fmt(r['baseline_ms'], 1):>12}  {cm:>13}  {sp:>8}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Analyze DCC pipeline results")
    p.add_argument("--results", default="./results/dcc_summary.csv")
    args = p.parse_args()

    if not Path(args.results).exists():
        sys.exit(f"File not found: {args.results}\n"
                 "Run dcc_pipeline.py first.")

    rows    = load_csv(args.results)
    ok      = [r for r in rows if r["status"] == "ok"]
    skipped = [r for r in rows if r["status"] != "ok"]

    print()
    divider("═")
    print("  DCC PIPELINE — RESULTS SUMMARY")
    divider("═")
    print()

    print_overview(ok, skipped)
    print_class_distribution(ok)
    print_q_error_stats(ok)
    print_speedup_stats(ok)
    print_top_slow(ok)

    divider("═")
    print(f"  Source: {args.results}")
    divider("═")
    print()


if __name__ == "__main__":
    main()
