"""
dcc_pipeline.py  (v2)
---------------------
Changes from v1:
  1. Skips .sql files that are not SELECT queries (schema, indexes, etc.)
  2. Counts all join node types correctly (Hash Join, Merge Join, Nested Loop)
  3. Correlated predicates correction now uses CREATE STATISTICS on the
     worst scan node's table + its top columns, then re-ANALYZEs, instead
     of the blunt enable_nestloop = off hint.

Usage:
    python dcc_pipeline.py --db imdb --user <user> --queries . --output ./results
"""

import argparse
import csv
import os
import glob
import time
import sys
from pathlib import Path

try:
    import psycopg2
except ImportError:
    sys.exit("Missing dependency: pip install psycopg2-binary")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCAN_Q_THRESHOLD  = 5.0
JOIN_Q_THRESHOLD  = 10.0
PROPAGATION_RATIO = 2.0
QUERY_TIMEOUT_MS  = 120000

# Only apply error_propagation correction to queries slow enough to benefit.
# Fast queries (<500ms) regress because replanning overhead exceeds any gain.
ERROR_PROPAGATION_THRESHOLD_MS = 500.0

# All node type strings that represent a join
JOIN_NODE_TYPES = {"Hash Join", "Merge Join", "Nested Loop"}

CORRECTIONS = {
    # correlated_predicates: handled dynamically via CREATE STATISTICS — see below
    "join_explosion": [
        "SET join_collapse_limit = 1;",
        "SET from_collapse_limit = 1;",
        "SET enable_hashjoin = on;",
    ],
    # FIX: gentler hints for error_propagation — nudge the planner toward
    # merge joins on large intermediates without locking the join order entirely.
    # Lowering geqo_threshold forces the genetic optimizer to explore more join
    # orderings; favouring merge/hash over nested loop avoids the worst cascades.
    "error_propagation": [
        "SET geqo_threshold = 6;",
        "SET geqo_effort = 10;",
        "SET enable_nestloop = off;",
        "SET enable_mergejoin = on;",
        "SET enable_hashjoin = on;",
    ],
    "negligible": [],
}


# ---------------------------------------------------------------------------
# Phase 1 — Diagnose
# ---------------------------------------------------------------------------

def walk_plan(node, depth=0, records=None):
    """Recursively extract q-error info from every node in a JSON plan tree."""
    if records is None:
        records = []

    estimated = max(node.get("Plan Rows", 1), 1)
    actual    = node.get("Actual Rows", 0)

    if actual == 0 and estimated == 0:
        q_error = 1.0
    elif actual == 0:
        q_error = float(estimated)
    elif estimated == 0:
        q_error = float(actual)
    else:
        q_error = max(actual / estimated, estimated / actual)

    node_type = node.get("Node Type", "Unknown")

    records.append({
        "depth":     depth,
        "node_type": node_type,
        "relation":  node.get("Relation Name", ""),
        "estimated": estimated,
        "actual":    actual,
        "q_error":   q_error,
        "actual_ms": node.get("Actual Total Time", 0) * node.get("Actual Loops", 1),
        "is_join":   node_type in JOIN_NODE_TYPES,
        "is_scan":   "Scan" in node_type or "Index" in node_type,
    })

    for child in node.get("Plans", []):
        walk_plan(child, depth + 1, records)

    return records


def diagnose(plan_json):
    """Return per-node records and a summary dict for one query plan."""
    nodes    = walk_plan(plan_json["Plan"])
    q_errors = [n["q_error"] for n in nodes]

    return nodes, {
        "max_q_error":     max(q_errors),
        "median_q_error":  sorted(q_errors)[len(q_errors) // 2],
        "join_count":      sum(1 for n in nodes if n["is_join"]),   # FIX: use is_join flag
        "nodes_over_10x":  sum(1 for q in q_errors if q >= 10),
        "nodes_over_100x": sum(1 for q in q_errors if q >= 100),
        "worst_node":      max(nodes, key=lambda n: n["q_error"]),
        "exec_ms":         plan_json.get("Execution Time", 0),
    }


# ---------------------------------------------------------------------------
# Phase 2 — Classify
# ---------------------------------------------------------------------------

def classify(nodes, summary):
    """
    Assign a root-cause category based on where q-errors appear in the plan.

      1. negligible            — max q-error below threshold
      2. correlated_predicates — worst node is a scan (single-table filter failure)
      3. error_propagation     — join q-error >> scan q-error (cascade amplification)
      4. join_explosion        — large join-level error with well-estimated scans
    """
    if summary["max_q_error"] < SCAN_Q_THRESHOLD:
        return "negligible"

    scan_nodes = [n for n in nodes if n["is_scan"] and n["q_error"] >= SCAN_Q_THRESHOLD]
    join_nodes = [n for n in nodes if n["is_join"] and n["q_error"] >= JOIN_Q_THRESHOLD]

    if not join_nodes:
        return "correlated_predicates"

    max_scan_q = max((n["q_error"] for n in scan_nodes), default=1.0)
    max_join_q = max(n["q_error"] for n in join_nodes)

    if max_scan_q >= SCAN_Q_THRESHOLD and max_join_q >= PROPAGATION_RATIO * max_scan_q:
        return "error_propagation"

    return "join_explosion"


# ---------------------------------------------------------------------------
# Phase 3 — Correct
# ---------------------------------------------------------------------------

def build_statistics_correction(conn, nodes):
    """
    FIX: For correlated_predicates, find the scan node with the highest
    q-error, look up its table's columns, and issue CREATE STATISTICS +
    ANALYZE. Returns the stat name created so it can be dropped after,
    keeping the DB clean between queries.
    """
    scan_nodes = sorted(
        [n for n in nodes if n["is_scan"] and n["relation"]],
        key=lambda n: n["q_error"],
        reverse=True,
    )
    if not scan_nodes:
        return None, None

    table = scan_nodes[0]["relation"]

    with conn.cursor() as cur:
        try:
            cur.execute("""
                SELECT attname FROM pg_attribute
                WHERE attrelid = %s::regclass
                  AND attnum > 0
                  AND NOT attisdropped
                ORDER BY attnum LIMIT 6;
            """, (table,))
            columns = [row[0] for row in cur.fetchall()]
        except Exception:
            return None, None

    if len(columns) < 2:
        return None, None

    col_list  = ", ".join(columns[:4])
    stat_name = f"dcc_stat_{table}"

    with conn.cursor() as cur:
        try:
            # Drop if exists from a previous run
            cur.execute(f"DROP STATISTICS IF EXISTS {stat_name};")
            cur.execute(
                f"CREATE STATISTICS {stat_name} (ndistinct, dependencies) "
                f"ON {col_list} FROM {table};"
            )
            cur.execute(f"ANALYZE {table};")
            conn.commit()
            return stat_name, table
        except Exception:
            conn.rollback()
            return None, None


def cleanup_statistics(conn, stat_name):
    """Drop the temporary statistics object after the corrected run."""
    if not stat_name:
        return
    with conn.cursor() as cur:
        try:
            cur.execute(f"DROP STATISTICS IF EXISTS {stat_name};")
            conn.commit()
        except Exception:
            conn.rollback()


def run_explain(conn, sql, hints=None):
    """
    Run EXPLAIN ANALYZE (FORMAT JSON) with optional session-level hints.
    Always rolls back — no data is modified.
    """
    with conn.cursor() as cur:
        try:
            cur.execute("BEGIN;")
            cur.execute(f"SET statement_timeout = {QUERY_TIMEOUT_MS};")
            if hints:
                for hint in hints:
                    cur.execute(hint)

            cur.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}")
            plan = cur.fetchone()[0][0]
            conn.rollback()
            return plan

        except Exception as exc:
            conn.rollback()
            raise exc


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def is_select_query(sql):
    """FIX: skip schema/index files — only run actual SELECT queries."""
    first_word = sql.strip().split()[0].upper() if sql.strip() else ""
    return first_word == "SELECT"


def process_query(conn, name, sql):
    """Run the full DCC cycle for one query. Returns a flat result dict."""
    row = {
        "query":            name,
        "error_class":      None,
        "baseline_ms":      None,
        "corrected_ms":     None,
        "speedup":          None,
        "max_q_error":      None,
        "median_q_error":   None,
        "join_count":       None,
        "nodes_over_10x":   None,
        "nodes_over_100x":  None,
        "worst_node_type":  None,
        "worst_node_rel":   None,
        "status":           "ok",
    }

    # --- Baseline run ---
    try:
        baseline_plan = run_explain(conn, sql)
    except Exception as exc:
        row["status"] = f"error: {exc}"
        return row

    nodes, summary = diagnose(baseline_plan)
    error_class    = classify(nodes, summary)

    row.update({
        "baseline_ms":     round(summary["exec_ms"], 2),
        "max_q_error":     round(summary["max_q_error"], 2),
        "median_q_error":  round(summary["median_q_error"], 2),
        "join_count":      summary["join_count"],
        "nodes_over_10x":  summary["nodes_over_10x"],
        "nodes_over_100x": summary["nodes_over_100x"],
        "worst_node_type": summary["worst_node"]["node_type"],
        "worst_node_rel":  summary["worst_node"]["relation"],
        "error_class":     error_class,
    })

    # --- Corrected run ---
    # For error_propagation, skip correction on fast queries — the replanning
    # overhead outweighs any gain when baseline is under the threshold.
    if (error_class == "error_propagation"
            and summary["exec_ms"] < ERROR_PROPAGATION_THRESHOLD_MS):
        row["corrected_ms"] = row["baseline_ms"]
        row["speedup"] = 1.0
        return row

    stat_name = None
    try:
        if error_class == "correlated_predicates":
            # FIX: use CREATE STATISTICS instead of blunt planner hint
            stat_name, _ = build_statistics_correction(conn, nodes)
            corrected_plan = run_explain(conn, sql)

        elif error_class in CORRECTIONS and CORRECTIONS[error_class]:
            corrected_plan = run_explain(conn, sql, hints=CORRECTIONS[error_class])

        else:
            row["corrected_ms"] = row["baseline_ms"]
            row["speedup"] = 1.0
            return row

        _, corrected_summary = diagnose(corrected_plan)
        corrected_ms = corrected_summary["exec_ms"]
        row["corrected_ms"] = round(corrected_ms, 2)
        row["speedup"] = round(
            summary["exec_ms"] / corrected_ms if corrected_ms > 0 else 1.0, 4
        )

    except Exception as exc:
        row["status"] = f"correction_error: {exc}"
    finally:
        cleanup_statistics(conn, stat_name)

    return row


def run(args):
    query_files = sorted(glob.glob(os.path.join(args.queries, "*.sql")))
    if not query_files:
        sys.exit(f"No .sql files found in: {args.queries}")

    Path(args.output).mkdir(parents=True, exist_ok=True)
    out_csv = os.path.join(args.output, "dcc_summary.csv")

    print(f"\nConnecting to {args.user}@{args.host}:{args.port}/{args.db} ...")
    conn = psycopg2.connect(
        host=args.host, port=args.port,
        dbname=args.db, user=args.user, password=args.password,
    )
    conn.autocommit = False

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM title;")
        print(f"Connected — title table has {cur.fetchone()[0]:,} rows.\n")

    results = []

    with open(out_csv, "w", newline="") as fh:
        writer = None

        for i, qf in enumerate(query_files, 1):
            name = Path(qf).stem
            sql  = Path(qf).read_text().strip()

            # FIX: skip non-SELECT files
            if not is_select_query(sql):
                print(f"[{i:3d}/{len(query_files)}] {name} ... SKIPPED (not a SELECT)")
                continue

            print(f"[{i:3d}/{len(query_files)}] {name} ...", end=" ", flush=True)
            row = process_query(conn, name, sql)
            results.append(row)

            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                writer.writeheader()

            writer.writerow(row)
            fh.flush()

            if row["status"] == "ok":
                sp = f"speedup={row['speedup']:.2f}x" if row["speedup"] else ""
                print(f"class={row['error_class']}  "
                      f"max_q={row['max_q_error']}  "
                      f"baseline={row['baseline_ms']}ms  {sp}")
            else:
                print(f"SKIPPED — {row['status']}")

    conn.close()
    print(f"\nResults written to: {out_csv}")
    return results


def main():
    p = argparse.ArgumentParser(description="DCC Pipeline v2 for JOB benchmark")
    p.add_argument("--host",     default="localhost")
    p.add_argument("--port",     default=5432, type=int)
    p.add_argument("--db",       required=True)
    p.add_argument("--user",     default="postgres")
    p.add_argument("--password", default="")
    p.add_argument("--queries",  default=".",
                   help="Folder containing JOB .sql files")
    p.add_argument("--output",   default="./results",
                   help="Folder to write dcc_summary.csv")
    run(p.parse_args())


if __name__ == "__main__":
    main()
