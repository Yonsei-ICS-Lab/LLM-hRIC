import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import normalize_sd
from .schema import connect_db, init_schema


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RntiSliceMapping:
    rnti: str
    ue_id: str
    plmn: str
    sst: int
    sd: str


@dataclass
class UeSummary:
    mapping: RntiSliceMapping
    dl_th_mbps: float | None = None
    ul_th_mbps: float | None = None
    dl_prb: float | None = None
    dl_bler: float | None = None
    dl_buffer_bytes: float | None = None
    wb_cqi: float | None = None
    channel_valid: bool = False
    dl_source: str = "none"
    ul_source: str = "none"
    source_sample_count: int = 0
    counter_reset: bool = False


def normalize_rnti(rnti: int | str) -> str:
    if isinstance(rnti, str):
        value = int(rnti, 0)
    else:
        value = int(rnti)
    if value < 0 or value > 0xFFFF:
        raise ValueError(f"RNTI out of range: {rnti}")
    return f"0x{value:04x}"


def indication_ts_ms(ind: Any) -> int:
    tstamp = int(getattr(ind, "tstamp", 0) or 0)
    if tstamp <= 0:
        return int(time.time() * 1000)
    if tstamp > 10_000_000_000_000_000:
        return tstamp // 1_000_000
    if tstamp > 10_000_000_000:
        return tstamp // 1000
    return tstamp


def _get_number(obj: Any, name: str) -> float | None:
    if not hasattr(obj, name):
        return None
    value = getattr(obj, name)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iter_stats(seq: Any):
    try:
        count = len(seq)
    except TypeError:
        return
    for idx in range(count):
        yield seq[idx]


def _rate_mbps(delta_bytes: float, delta_ms: int) -> float | None:
    if delta_ms <= 0 or delta_bytes < 0:
        return None
    return (delta_bytes * 8.0) / (delta_ms * 1000.0)


def _preferred_rate(primary: tuple[float, int] | None, fallback: tuple[float, int] | None) -> float | None:
    rate = _rate_mbps(*primary) if primary else None
    if rate is not None and rate > 0:
        return rate
    fallback_rate = _rate_mbps(*fallback) if fallback else None
    if fallback_rate is not None:
        return fallback_rate
    return rate


def load_rnti_slice_map(cfg: dict) -> dict[str, RntiSliceMapping]:
    auto = _discover_rnti_slice_map(cfg)
    if auto:
        LOG.info("Using %d UE-identity RNTI mappings discovered from nrUE logs", len(auto))
        return auto

    mappings = {}
    for entry in cfg.get("monitor", {}).get("rnti_slice_map", []):
        rnti = normalize_rnti(entry["rnti"])
        mappings[rnti] = RntiSliceMapping(
            rnti=rnti,
            ue_id=str(entry["ue_id"]),
            plmn=str(entry.get("plmn", "20899")),
            sst=int(entry["sst"]),
            sd=normalize_sd(entry["sd"]),
        )
    return mappings


def _discover_rnti_slice_map(cfg: dict) -> dict[str, RntiSliceMapping]:
    monitor_cfg = cfg.get("monitor", {})
    if not monitor_cfg.get("auto_rnti_from_gnb_log", False):
        return {}
    gnb_log = Path(monitor_cfg.get("gnb_log", "/tmp/llm_hric/e2e_rfsim/logs/gnb.log"))
    log_dir = Path(monitor_cfg.get("nrue_log_dir", str(gnb_log.parent)))
    catalog = cfg.get("ue_catalog", [])
    if not catalog:
        return {}

    def tail_text(path: Path) -> str:
        try:
            with path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - 8 * 1024 * 1024))
                return handle.read().decode("utf-8", errors="ignore")
        except OSError as exc:
            LOG.warning("cannot read RNTI discovery log %s: %s", path, exc)
            return ""

    # CU-UE-ID reflects attach order, not ue_catalog identity. The UE-side log
    # is the source that binds a stable UE config/IMSI to its current C-RNTI.
    ue_rntis: dict[str, str] = {}
    pattern = re.compile(r"UE\s+0\s+RNTI\s+([0-9a-fA-F]+)\s+stats")
    for ue in catalog:
        index = int(ue.get("index", str(ue["ue_id"]).removeprefix("ue")))
        matches = list(pattern.finditer(tail_text(log_dir / f"nrUE{index}.log")))
        if matches:
            ue_rntis[str(ue["ue_id"])] = normalize_rnti(f"0x{matches[-1].group(1)}")
    if len(ue_rntis) != len(catalog) or len(set(ue_rntis.values())) != len(catalog):
        LOG.warning(
            "nrUE RNTI discovery found %d unique mappings for %d UEs; refusing attach-order mapping",
            len(set(ue_rntis.values())), len(catalog),
        )
        return {}

    gnb_rntis = {
        normalize_rnti(f"0x{match.group(1)}")
        for match in re.finditer(r"UE RNTI ([0-9a-fA-F]+) CU-UE-ID \d+", tail_text(gnb_log))
    }
    if gnb_rntis and not set(ue_rntis.values()).issubset(gnb_rntis):
        LOG.warning("nrUE RNTIs do not match the active gNB UE set; refusing stale mapping")
        return {}

    mappings: dict[str, RntiSliceMapping] = {}
    default_plmn = cfg.get("slice_catalog", [{}])[0].get("plmn", "20899")
    for ue in catalog:
        rnti = ue_rntis[str(ue["ue_id"])]
        mappings[rnti] = RntiSliceMapping(
            rnti=rnti,
            ue_id=str(ue["ue_id"]),
            plmn=str(ue.get("plmn", default_plmn)),
            sst=int(ue["sst"]),
            sd=normalize_sd(ue["sd"]),
        )
    return mappings


# Back-off between attempts when the DB write lock is held by another process. Each attempt
# already waits up to busy_timeout (5 s) per statement, so the indication is only dropped
# after the lock has been unavailable for well over half a minute.
LOCK_RETRY_DELAYS_S = (0.05, 0.2, 0.5, 1.0, 2.0)


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class RicSmDbWriter:
    def __init__(self, cfg: dict, db_path: str | None = None, period_ms: int = 100):
        self.cfg = cfg
        self.db_path = db_path or cfg.get("db_path", "/tmp/llm_hric/llm_hric.sqlite3")
        self.period_ms = int(period_ms)
        self.rnti_map = load_rnti_slice_map(cfg)
        self.conn = connect_db(self.db_path)
        self.conn.execute("PRAGMA busy_timeout=5000")
        init_schema(self.conn)
        self.unknown_rntis: set[str] = set()
        self.last_mapping_refresh_ms = 0
        self.last_flush_ms = 0
        self.last_window_start_ms = 0
        self.lock = threading.RLock()
        LOG.info("FlexRIC SM DB writer using %d configured RNTI mappings", len(self.rnti_map))

    def close(self) -> None:
        self.conn.close()

    def _mapping_for_rnti(self, rnti: str) -> RntiSliceMapping | None:
        mapping = self.rnti_map.get(rnti)
        now = int(time.time() * 1000)
        if mapping is None and now - self.last_mapping_refresh_ms >= 1000:
            self.last_mapping_refresh_ms = now
            discovered = _discover_rnti_slice_map(self.cfg)
            if discovered:
                self.rnti_map.update(discovered)
                self.unknown_rntis.difference_update(discovered)
                mapping = self.rnti_map.get(rnti)
                LOG.info("refreshed runtime RNTI map with %d UE identities", len(discovered))
        if mapping is None and rnti not in self.unknown_rntis:
            self.unknown_rntis.add(rnti)
            LOG.warning("unknown RNTI %s; add it to monitor.rnti_slice_map to include it in LLM-hRIC DB", rnti)
        return mapping

    def _mapping_fields(self, mapping: RntiSliceMapping | None) -> tuple[str | None, str | None, int | None, str | None]:
        if mapping is None:
            return None, None, None, None
        return mapping.ue_id, mapping.plmn, mapping.sst, mapping.sd

    def _normalize_ind_rnti(self, rnti_raw: int | str) -> str | None:
        try:
            return normalize_rnti(rnti_raw)
        except ValueError as exc:
            LOG.warning("invalid RNTI in SM indication: %s", exc)
            return None

    def _write_with_retry(self, what: str, write) -> None:
        """Run one indication's writes as a unit. On a lock timeout, roll the transaction back,
        restore the summary-window state it may have advanced, back off and redo the whole
        indication, instead of dropping it. Raises only after all retries are exhausted."""
        saved = (self.last_flush_ms, self.last_window_start_ms)
        for attempt in range(len(LOCK_RETRY_DELAYS_S) + 1):
            try:
                write()
                if attempt:
                    LOG.info("%s write succeeded after %d lock retr%s", what, attempt, "y" if attempt == 1 else "ies")
                return
            except sqlite3.OperationalError as exc:
                self.conn.rollback()
                self.last_flush_ms, self.last_window_start_ms = saved
                if not _is_lock_error(exc) or attempt == len(LOCK_RETRY_DELAYS_S):
                    if _is_lock_error(exc):
                        LOG.error("%s write dropped: database still locked after %d retries", what, attempt)
                    raise
                LOG.warning("%s write hit '%s'; retry %d/%d", what, exc, attempt + 1, len(LOCK_RETRY_DELAYS_S))
                time.sleep(LOCK_RETRY_DELAYS_S[attempt])

    def observe_mac(self, ind: Any) -> None:
        with self.lock:
            ts_ms = indication_ts_ms(ind)
            recv_ts_ms = int(time.time() * 1000)
            self._write_with_retry("MAC", lambda: self._write_mac(ind, ts_ms, recv_ts_ms))

    def _write_mac(self, ind: Any, ts_ms: int, recv_ts_ms: int) -> None:
        for ue in _iter_stats(getattr(ind, "ue_stats", [])):
            rnti = self._normalize_ind_rnti(getattr(ue, "rnti", -1))
            if rnti is None:
                continue
            mapping = self._mapping_for_rnti(rnti)
            self._insert_mac_raw(ts_ms, recv_ts_ms, rnti, mapping, ue)
        # An empty UE list is a valid topology state. Keep the slice-level
        # clock moving so consumers observe UE departure instead of a
        # stale last-known state.
        if ts_ms > self.last_flush_ms:
            self.flush_summary(ts_ms)
        else:
            self.conn.commit()

    def observe_bearers(self, source: str, ind: Any) -> None:
        if source not in {"rlc", "pdcp"}:
            raise ValueError(f"unsupported bearer source: {source}")
        with self.lock:
            ts_ms = indication_ts_ms(ind)
            recv_ts_ms = int(time.time() * 1000)
            self._write_with_retry(source.upper(), lambda: self._write_bearers(source, ind, ts_ms, recv_ts_ms))

    def _write_bearers(self, source: str, ind: Any, ts_ms: int, recv_ts_ms: int) -> None:
        for rb in _iter_stats(getattr(ind, "rb_stats", [])):
            rnti = self._normalize_ind_rnti(getattr(rb, "rnti", -1))
            if rnti is None:
                continue
            mapping = self._mapping_for_rnti(rnti)
            self._insert_bearer_raw(source, ts_ms, recv_ts_ms, rnti, mapping, rb)
        if ts_ms == self.last_flush_ms:
            # MAC commonly arrives just before RLC/PDCP for the same SM
            # timestamp. Re-derive that interval so the preferred bearer
            # counters replace the initial MAC fallback.
            self.flush_summary(ts_ms)
        else:
            self.conn.commit()

    def observe_gtp(self, ind: Any) -> None:
        with self.lock:
            ts_ms = indication_ts_ms(ind)
            recv_ts_ms = int(time.time() * 1000)
            self._write_with_retry("GTP", lambda: self._write_gtp(ind, ts_ms, recv_ts_ms))

    def _write_gtp(self, ind: Any, ts_ms: int, recv_ts_ms: int) -> None:
        for stat in _iter_stats(getattr(ind, "gtp_stats", [])):
            rnti = self._normalize_ind_rnti(getattr(stat, "rnti", -1))
            if rnti is None:
                continue
            mapping = self._mapping_for_rnti(rnti)
            ue_id, plmn, sst, sd = self._mapping_fields(mapping)
            self.conn.execute(
                """
                INSERT INTO gtp_tunnel_stats_raw
                  (ts_ms, recv_ts_ms, rnti, ue_id, plmn, sst, sd, qfi, teidgnb, teidupf)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_ms,
                    recv_ts_ms,
                    rnti,
                    ue_id,
                    plmn,
                    sst,
                    sd,
                    _get_number(stat, "qfi"),
                    _get_number(stat, "teidgnb"),
                    _get_number(stat, "teidupf"),
                ),
            )
        self.conn.commit()

    def flush(self, ts_ms: int | None = None) -> None:
        with self.lock:
            window_end_ms = int(ts_ms or time.time() * 1000)
            self._write_with_retry("summary", lambda: self.flush_summary(window_end_ms))

    def flush_summary(self, window_end_ms: int) -> None:
        window_end_ms = int(window_end_ms)
        if window_end_ms == self.last_flush_ms:
            window_start_ms = self.last_window_start_ms
        else:
            window_start_ms = self.last_flush_ms if self.last_flush_ms else window_end_ms - self.period_ms
        current_mac = self._latest_mac_by_rnti(window_start_ms, window_end_ms)
        self.conn.execute("DELETE FROM ue_slice_throughput WHERE ts_ms = ?", (window_end_ms,))
        self.conn.execute("DELETE FROM network_state WHERE ts_ms = ?", (window_end_ms,))
        self.conn.execute("DELETE FROM ue_metric_provenance WHERE ts_ms = ?", (window_end_ms,))
        ue_rows: list[UeSummary] = []
        slice_rows: dict[tuple[str, int, str], dict[str, Any]] = {
            (str(item.get("plmn", "20899")), int(item["sst"]), normalize_sd(item["sd"])): {
                "ue": set(), "dl": 0.0, "ul": 0.0, "prb": 0.0, "bler": [],
                "buffer": 0.0, "buffer_samples": 0, "cqi": [], "channel_samples": 0,
            }
            for item in self.cfg.get("slice_catalog", [])
        }
        for rnti, mac_row in sorted(current_mac.items()):
            mapping = self.rnti_map.get(rnti)
            if mapping is None:
                continue
            summary = self._derive_ue_summary(mapping, mac_row, window_start_ms, window_end_ms)
            ue_rows.append(summary)
            self._accumulate_slice_summary(slice_rows, summary)

        for summary in ue_rows:
            self._insert_ue_summary(window_end_ms, summary)
            self._insert_provenance(window_start_ms, window_end_ms, summary)
        self._insert_slice_rows(window_end_ms, slice_rows)
        self.last_window_start_ms = window_start_ms
        self.last_flush_ms = window_end_ms
        self.conn.commit()

    def _summary_ts(self, ts_ms: int) -> int:
        return int(ts_ms)

    def _insert_mac_raw(self, ts_ms: int, recv_ts_ms: int, rnti: str, mapping: RntiSliceMapping | None, ue: Any) -> None:
        ue_id, plmn, sst, sd = self._mapping_fields(mapping)
        self.conn.execute(
            """
            INSERT INTO mac_ue_stats_raw
              (ts_ms, recv_ts_ms, rnti, ue_id, plmn, sst, sd,
               dl_aggr_tbs, ul_aggr_tbs, dl_aggr_bytes_sdus, ul_aggr_bytes_sdus,
               dl_aggr_prb, ul_aggr_prb, dl_sched_rb, ul_sched_rb,
               dl_bler, ul_bler, pusch_snr, pucch_snr, wb_cqi,
               dl_mcs1, ul_mcs1, bsr, phr)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_ms,
                recv_ts_ms,
                rnti,
                ue_id,
                plmn,
                sst,
                sd,
                _get_number(ue, "dl_aggr_tbs"),
                _get_number(ue, "ul_aggr_tbs"),
                _get_number(ue, "dl_aggr_bytes_sdus"),
                _get_number(ue, "ul_aggr_bytes_sdus"),
                _get_number(ue, "dl_aggr_prb"),
                _get_number(ue, "ul_aggr_prb"),
                _get_number(ue, "dl_sched_rb"),
                _get_number(ue, "ul_sched_rb"),
                _get_number(ue, "dl_bler"),
                _get_number(ue, "ul_bler"),
                _get_number(ue, "pusch_snr"),
                _get_number(ue, "pucch_snr"),
                _get_number(ue, "wb_cqi"),
                _get_number(ue, "dl_mcs1"),
                _get_number(ue, "ul_mcs1"),
                _get_number(ue, "bsr"),
                _get_number(ue, "phr"),
            ),
        )

    def _insert_bearer_raw(self, source: str, ts_ms: int, recv_ts_ms: int, rnti: str, mapping: RntiSliceMapping | None, rb: Any) -> None:
        table = "pdcp_rb_stats_raw" if source == "pdcp" else "rlc_rb_stats_raw"
        ue_id, plmn, sst, sd = self._mapping_fields(mapping)
        self.conn.execute(
            f"""
            INSERT INTO {table}
              (ts_ms, recv_ts_ms, rnti, ue_id, plmn, sst, sd, rbid, txsdu_bytes, rxsdu_bytes
               {', txbuf_occ_bytes' if source == 'rlc' else ''})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?{', ?' if source == 'rlc' else ''})
            """,
            (
                ts_ms,
                recv_ts_ms,
                rnti,
                ue_id,
                plmn,
                sst,
                sd,
                str(getattr(rb, "rbid", "rb")),
                _get_number(rb, "txsdu_bytes"),
                _get_number(rb, "rxsdu_bytes"),
                *([_get_number(rb, "txbuf_occ_bytes")] if source == "rlc" else []),
            ),
        )

    def _latest_mac_by_rnti(self, window_start_ms: int, window_end_ms: int) -> dict[str, Any]:
        rows = self.conn.execute(
            """
            SELECT * FROM mac_ue_stats_raw
            WHERE ts_ms > ? AND ts_ms <= ? AND ue_id IS NOT NULL
            ORDER BY rnti, ts_ms, rowid
            """,
            (window_start_ms, window_end_ms),
        ).fetchall()
        latest: dict[str, Any] = {}
        for row in rows:
            latest[row["rnti"]] = row
        return latest

    def _previous_row(self, table: str, rnti: str, ts_ms: int, rbid: str | None = None) -> Any | None:
        if rbid is None:
            return self.conn.execute(
                f"SELECT * FROM {table} WHERE rnti = ? AND ts_ms < ? ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
                (rnti, ts_ms),
            ).fetchone()
        return self.conn.execute(
            f"SELECT * FROM {table} WHERE rnti = ? AND rbid = ? AND ts_ms < ? ORDER BY ts_ms DESC, rowid DESC LIMIT 1",
            (rnti, rbid, ts_ms),
        ).fetchone()

    def _counter_rate(self, current: Any, previous: Any | None, field: str) -> float | None:
        if previous is None or current[field] is None or previous[field] is None:
            return None
        delta = float(current[field]) - float(previous[field])
        delta_ms = int(current["ts_ms"]) - int(previous["ts_ms"])
        return _rate_mbps(delta, delta_ms)

    def _counter_delta(self, current: Any, previous: Any | None, field: str) -> float | None:
        if previous is None or current[field] is None or previous[field] is None:
            return None
        delta = float(current[field]) - float(previous[field])
        delta_ms = int(current["ts_ms"]) - int(previous["ts_ms"])
        if delta < 0 or delta_ms <= 0:
            return None
        return delta

    def _mac_rate(self, mac_row: Any, direction: str) -> float | None:
        previous = self._previous_row("mac_ue_stats_raw", mac_row["rnti"], int(mac_row["ts_ms"]))
        if direction == "dl":
            primary = self._counter_rate(mac_row, previous, "dl_aggr_bytes_sdus")
            fallback = self._counter_rate(mac_row, previous, "dl_aggr_tbs")
        else:
            primary = self._counter_rate(mac_row, previous, "ul_aggr_bytes_sdus")
            fallback = self._counter_rate(mac_row, previous, "ul_aggr_tbs")
        if primary is not None and primary > 0:
            return primary
        if fallback is not None:
            return fallback
        return primary

    def _bearer_rates(self, table: str, rnti: str, window_start_ms: int, window_end_ms: int) -> tuple[float | None, float | None, int, bool]:
        rows = self.conn.execute(
            f"""
            SELECT * FROM {table}
            WHERE rnti = ? AND ts_ms > ? AND ts_ms <= ?
            ORDER BY rbid, ts_ms, rowid
            """,
            (rnti, window_start_ms, window_end_ms),
        ).fetchall()
        latest: dict[str, Any] = {}
        for row in rows:
            latest[row["rbid"]] = row
        dl_total = 0.0
        ul_total = 0.0
        has_dl = False
        has_ul = False
        counter_reset = False
        for rbid, row in latest.items():
            previous = self._previous_row(table, rnti, int(row["ts_ms"]), rbid)
            dl = self._counter_rate(row, previous, "txsdu_bytes")
            ul = self._counter_rate(row, previous, "rxsdu_bytes")
            if previous is not None:
                counter_reset |= (
                    (row["txsdu_bytes"] is not None and previous["txsdu_bytes"] is not None and row["txsdu_bytes"] < previous["txsdu_bytes"])
                    or (row["rxsdu_bytes"] is not None and previous["rxsdu_bytes"] is not None and row["rxsdu_bytes"] < previous["rxsdu_bytes"])
                )
            if dl is not None:
                dl_total += dl
                has_dl = True
            if ul is not None:
                ul_total += ul
                has_ul = True
        return (dl_total if has_dl else None, ul_total if has_ul else None, len(rows), counter_reset)

    def _rlc_buffer_bytes(self, rnti: str, window_start_ms: int, window_end_ms: int) -> float | None:
        """Return the latest RLC TX queue gauge for each bearer in this window."""
        rows = self.conn.execute(
            """
            SELECT * FROM rlc_rb_stats_raw
            WHERE rnti = ? AND ts_ms > ? AND ts_ms <= ?
            ORDER BY rbid, ts_ms, rowid
            """,
            (rnti, window_start_ms, window_end_ms),
        ).fetchall()
        latest: dict[str, Any] = {}
        for row in rows:
            latest[row["rbid"]] = row
        values = [float(row["txbuf_occ_bytes"]) for row in latest.values() if row["txbuf_occ_bytes"] is not None]
        return sum(values) if values else None

    def _first_not_none(self, *values: float | None) -> float | None:
        for value in values:
            if value is not None:
                return value
        return None

    def _derive_ue_summary(self, mapping: RntiSliceMapping, mac_row: Any, window_start_ms: int, window_end_ms: int) -> UeSummary:
        pdcp_dl, pdcp_ul, pdcp_count, pdcp_reset = self._bearer_rates("pdcp_rb_stats_raw", mapping.rnti, window_start_ms, window_end_ms)
        rlc_dl, rlc_ul, rlc_count, rlc_reset = self._bearer_rates("rlc_rb_stats_raw", mapping.rnti, window_start_ms, window_end_ms)
        mac_dl = self._mac_rate(mac_row, "dl")
        mac_ul = self._mac_rate(mac_row, "ul")
        previous_mac = self._previous_row("mac_ue_stats_raw", mapping.rnti, int(mac_row["ts_ms"]))
        dl_candidates = (("pdcp", pdcp_dl), ("rlc", rlc_dl), ("mac", mac_dl), ("zero", 0.0))
        ul_candidates = (("pdcp", pdcp_ul), ("rlc", rlc_ul), ("mac", mac_ul), ("zero", 0.0))
        def select_source(candidates):
            positive = next(((source, value) for source, value in candidates if value is not None and value > 0), None)
            if positive is not None:
                return positive
            return next((source, value) for source, value in candidates if value is not None)

        dl_source, dl_value = select_source(dl_candidates)
        ul_source, ul_value = select_source(ul_candidates)
        mac_reset = previous_mac is not None and any(
            mac_row[field] is not None and previous_mac[field] is not None and mac_row[field] < previous_mac[field]
            for field in ("dl_aggr_bytes_sdus", "ul_aggr_bytes_sdus", "dl_aggr_tbs", "ul_aggr_tbs", "dl_aggr_prb")
        )
        wb_cqi = float(mac_row["wb_cqi"]) if mac_row["wb_cqi"] is not None else None
        dl_bler = float(mac_row["dl_bler"]) if mac_row["dl_bler"] is not None else None
        channel_valid = (
            wb_cqi is not None and 0.0 <= wb_cqi <= 15.0
            and dl_bler is not None and 0.0 <= dl_bler <= 1.0
        )
        return UeSummary(
            mapping=mapping,
            dl_th_mbps=dl_value,
            ul_th_mbps=ul_value,
            dl_prb=self._counter_delta(mac_row, previous_mac, "dl_aggr_prb") or 0.0,
            dl_bler=dl_bler,
            dl_buffer_bytes=self._rlc_buffer_bytes(mapping.rnti, window_start_ms, window_end_ms),
            wb_cqi=wb_cqi,
            channel_valid=channel_valid,
            dl_source=dl_source,
            ul_source=ul_source,
            source_sample_count=pdcp_count + rlc_count + 1,
            counter_reset=pdcp_reset or rlc_reset or mac_reset,
        )

    def _insert_provenance(self, window_start_ms: int, window_end_ms: int, summary: UeSummary) -> None:
        mapping = summary.mapping
        self.conn.execute(
            """INSERT INTO ue_metric_provenance(
                 ts_ms,window_start_ms,window_end_ms,computed_ts_ms,ue_id,rnti,
                 dl_source,ul_source,source_sample_count,counter_reset,mapping_valid)
               VALUES(?,?,?,?,?,?,?,?,?,?,1)""",
            (
                window_end_ms, window_start_ms, window_end_ms, int(time.time() * 1000),
                mapping.ue_id, mapping.rnti, summary.dl_source, summary.ul_source,
                summary.source_sample_count, int(summary.counter_reset),
            ),
        )

    def _insert_ue_summary(self, ts_ms: int, summary: UeSummary) -> None:
        mapping = summary.mapping
        self.conn.execute(
            """
            INSERT INTO ue_slice_throughput
              (ts_ms, plmn, sst, sd, ue_id, rnti, dl_th_mbps, ul_th_mbps)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_ms,
                mapping.plmn,
                mapping.sst,
                mapping.sd,
                mapping.ue_id,
                mapping.rnti,
                summary.dl_th_mbps,
                summary.ul_th_mbps,
            ),
        )

    def _accumulate_slice_summary(self, slice_rows: dict[tuple[str, int, str], dict[str, Any]], summary: UeSummary) -> None:
        mapping = summary.mapping
        key = (mapping.plmn, mapping.sst, mapping.sd)
        agg = slice_rows.setdefault(key, {
            "ue": set(), "dl": 0.0, "ul": 0.0, "prb": 0.0, "bler": [],
            "buffer": 0.0, "buffer_samples": 0, "cqi": [], "channel_samples": 0,
        })
        agg["ue"].add(mapping.rnti)
        if summary.dl_th_mbps is not None:
            agg["dl"] += summary.dl_th_mbps
        if summary.ul_th_mbps is not None:
            agg["ul"] += summary.ul_th_mbps
        if summary.dl_prb is not None:
            agg["prb"] += summary.dl_prb
        if summary.dl_bler is not None:
            agg["bler"].append(summary.dl_bler)
        if summary.dl_buffer_bytes is not None:
            agg["buffer"] += summary.dl_buffer_bytes
            agg["buffer_samples"] += 1
        if summary.channel_valid:
            agg["cqi"].append(summary.wb_cqi)
            agg["channel_samples"] += 1

    def _insert_slice_rows(self, ts_ms: int, slice_rows: dict[tuple[str, int, str], dict[str, Any]]) -> None:
        for (plmn, sst, sd), agg in slice_rows.items():
            bler = sum(agg["bler"]) / len(agg["bler"]) if agg["bler"] else None
            active_ues = len(agg["ue"])
            buffer_bytes = agg["buffer"] if active_ues == 0 or agg["buffer_samples"] == active_ues else None
            channel_valid = int(active_ues > 0 and agg["channel_samples"] == active_ues)
            wb_cqi = sum(agg["cqi"]) / len(agg["cqi"]) if channel_valid else None
            self.conn.execute(
                """
                INSERT INTO network_state
                  (ts_ms, plmn, sst, sd, ue_count, dl_th_mbps, ul_th_mbps, prb_used, bler,
                   latency_ms, dl_buffer_bytes, wb_cqi, channel_valid)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_ms,
                    plmn,
                    sst,
                    sd,
                    active_ues,
                    agg["dl"],
                    agg["ul"],
                    agg["prb"],
                    bler,
                    None,
                    buffer_bytes,
                    wb_cqi,
                    channel_valid,
                ),
            )
