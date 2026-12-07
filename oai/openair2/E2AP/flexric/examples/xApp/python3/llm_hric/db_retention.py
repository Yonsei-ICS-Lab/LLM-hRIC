"""Prune old raw telemetry from the LLM-hRIC SQLite DB.

The DB is written continuously (SM monitor ~20 rows/s per UE, KPM, DDPG actions) and was
never pruned; at 2.7 GB the controller's queries slowed down enough to stall the whole
pipeline. This service deletes rows older than `retention.keep_hours` from the high-rate raw
tables, in small batches so it never holds the write lock for long. Freed pages are reused
by new inserts, so the file stops growing; run `--vacuum` once (stack stopped) to shrink it.

Experiments are not affected: experiment_runner snapshots the whole DB into each run's
result directory, and analyze_results reads those snapshots. Tables holding experiment
results, replay data, actor versions, intents and policies are never touched.

    python -m llm_hric.db_retention              # service: prune every retention.interval_s
    python -m llm_hric.db_retention --once       # prune once and exit
    python -m llm_hric.db_retention --once --dry-run
    python -m llm_hric.db_retention --vacuum     # one-off, all writers stopped
    python -m llm_hric.db_retention --clear --archive DIR   # back up, delete all raw rows, VACUUM
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import time
from pathlib import Path

from .config import load_config
from .schema import connect_db, init_schema

LOG = logging.getLogger("llm_hric.db_retention")

# (table, time column). Every column here is indexed (see schema.py).
RAW_TABLES = (
    ("mac_ue_stats_raw", "ts_ms"),
    ("rlc_rb_stats_raw", "ts_ms"),
    ("pdcp_rb_stats_raw", "ts_ms"),
    ("gtp_tunnel_stats_raw", "ts_ms"),
    ("kpm_measurements_raw", "ts_ms"),
    ("ue_metric_provenance", "ts_ms"),
    ("ue_slice_throughput", "ts_ms"),
    ("network_state", "ts_ms"),
    ("applied_prb_policy", "ts_ms"),
    ("ddpg_actions", "ts_ms"),
    ("control_measurements", "ts_ms"),
    ("controller_ticks", "scheduled_ts_ms"),
    ("llm_guidance", "ts_ms"),
)

DEFAULTS = {"enabled": True, "keep_hours": 24, "interval_s": 600, "batch_rows": 2000, "batch_pause_ms": 20}


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def prune(conn: sqlite3.Connection, keep_hours: float, batch_rows: int, batch_pause_ms: int,
          dry_run: bool = False) -> dict[str, int]:
    cutoff = now_ms() - int(keep_hours * 3600 * 1000)
    deleted: dict[str, int] = {}
    for table, col in RAW_TABLES:
        if dry_run:
            deleted[table] = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} < ?", (cutoff,)).fetchone()[0]
            continue
        total = 0
        while True:
            # One short transaction per batch: the index range scan + delete keeps the write
            # lock for milliseconds, so the monitors and the controller are never starved.
            cur = conn.execute(
                f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {col} < ? LIMIT ?)",
                (cutoff, batch_rows),
            )
            conn.commit()
            total += cur.rowcount
            if cur.rowcount < batch_rows:
                break
            time.sleep(batch_pause_ms / 1000)
        deleted[table] = total
    if not dry_run and any(deleted.values()):
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config")
    parser.add_argument("--db-path")
    parser.add_argument("--keep-hours", type=float)
    parser.add_argument("--once", action="store_true", help="prune once and exit")
    parser.add_argument("--dry-run", action="store_true", help="only count rows that would be deleted")
    parser.add_argument("--vacuum", action="store_true", help="VACUUM to shrink the file (stop all writers first)")
    parser.add_argument("--clear", action="store_true",
                        help="delete ALL raw telemetry now and VACUUM (stop all writers first); "
                             "intents, policies, experiment and replay tables are kept")
    parser.add_argument("--archive", metavar="DIR", help="with --clear: back up the whole DB into DIR first")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    rcfg = {**DEFAULTS, **cfg.get("retention", {})}
    keep_hours = args.keep_hours if args.keep_hours is not None else float(rcfg["keep_hours"])
    db_path = args.db_path or cfg["db_path"]
    conn = connect_db(db_path)
    init_schema(conn)  # makes sure the time indexes the batched deletes rely on exist

    if args.clear:
        if args.archive:
            dest = Path(args.archive) / f"llm_hric-{time.strftime('%Y%m%d-%H%M%S')}.sqlite3"
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            with sqlite3.connect(dest) as dst:
                conn.backup(dst)
            LOG.info("archived DB to %s (%.1f MB) in %.1f s", dest, dest.stat().st_size / 1e6, time.monotonic() - t0)
        deleted = prune(conn, 0, batch_rows=50_000, batch_pause_ms=0)
        LOG.info("cleared %d raw rows: %s", sum(deleted.values()),
                 ", ".join(f"{t}={n}" for t, n in deleted.items() if n) or "nothing")
        args.vacuum = True

    if args.vacuum:
        t0 = time.monotonic()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("VACUUM")
        LOG.info("VACUUM done in %.1f s", time.monotonic() - t0)
        return

    if not rcfg["enabled"] and not args.once:
        LOG.info("retention disabled in config; exiting")
        return

    while True:
        t0 = time.monotonic()
        deleted = prune(conn, keep_hours, int(rcfg["batch_rows"]), int(rcfg["batch_pause_ms"]), args.dry_run)
        verb = "would delete" if args.dry_run else "deleted"
        LOG.info("%s %d rows older than %.1f h in %.1f s: %s", verb, sum(deleted.values()), keep_hours,
                 time.monotonic() - t0, ", ".join(f"{t}={n}" for t, n in deleted.items() if n) or "nothing")
        if args.once or args.dry_run:
            return
        time.sleep(float(rcfg["interval_s"]))


if __name__ == "__main__":
    main()
