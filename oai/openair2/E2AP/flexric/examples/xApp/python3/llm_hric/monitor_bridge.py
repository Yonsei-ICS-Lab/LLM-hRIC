import argparse
from pathlib import Path
import subprocess
import time

from .config import load_config, normalize_sd, slice_key
from .gui_state import insert_slice_total_throughput
from .policy import now_ms
from .schema import connect_db, init_schema


def _read_counter(ifname: str, counter: str, netns: str | None = None) -> int | None:
    path = Path("/sys/class/net") / ifname / "statistics" / counter
    try:
        if netns:
            result = subprocess.run(
                ["ip", "netns", "exec", netns, "cat", str(path)],
                check=True,
                capture_output=True,
                text=True,
            )
            return int(result.stdout.strip())
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _default_tun_map(slice_catalog: list[dict]) -> list[dict]:
    if not slice_catalog:
        return []
    first = slice_catalog[0]
    return [{"ifname": "oaitun_ue1", "ue_id": "ue1", "slice_key": slice_key(first["sst"], first["sd"])}]


def sample_tun_throughput(cfg: dict, prev: dict[str, tuple[int, int, int]]) -> tuple[list[dict], dict[str, tuple[int, int, int]]]:
    ts = now_ms()
    tun_map = cfg.get("monitor", {}).get("tun_interfaces") or _default_tun_map(cfg["slice_catalog"])
    samples = []
    next_prev = dict(prev)
    for item in tun_map:
        ifname = str(item["ifname"])
        netns = item.get("netns")
        netns = str(netns) if netns else None
        rx = _read_counter(ifname, "rx_bytes", netns)
        tx = _read_counter(ifname, "tx_bytes", netns)
        if rx is None or tx is None:
            continue
        prev_key = f"{netns or 'host'}:{ifname}"
        old = prev.get(prev_key)
        next_prev[prev_key] = (ts, rx, tx)
        if old is None:
            continue
        old_ts, old_rx, old_tx = old
        elapsed_s = max((ts - old_ts) / 1000.0, 0.001)
        samples.append({
            "slice_key": str(item["slice_key"]),
            "ue_id": str(item.get("ue_id", ifname)),
            "rnti": item.get("rnti"),
            "dl_th_mbps": max(0, rx - old_rx) * 8 / elapsed_s / 1_000_000,
            "ul_th_mbps": max(0, tx - old_tx) * 8 / elapsed_s / 1_000_000,
        })
    return samples, next_prev


def aggregate_by_slice(samples: list[dict]) -> dict[str, dict]:
    aggregated = {}
    for sample in samples:
        key = sample["slice_key"]
        item = aggregated.setdefault(key, {"ue_count": 0, "dl_th_mbps": 0.0, "ul_th_mbps": 0.0})
        item["ue_count"] += 1
        item["dl_th_mbps"] += float(sample.get("dl_th_mbps") or 0)
        item["ul_th_mbps"] += float(sample.get("ul_th_mbps") or 0)
    return aggregated


def seed_catalog_state(conn, slice_catalog: list[dict], ue_samples: list[dict] | None = None) -> None:
    ts = now_ms()
    ue_samples = ue_samples or []
    throughput = aggregate_by_slice(ue_samples)
    for item in slice_catalog:
        key = slice_key(item["sst"], item["sd"])
        sample = throughput.get(key, {})
        conn.execute(
            """
            INSERT INTO network_state(ts_ms, plmn, sst, sd, ue_count, dl_th_mbps, ul_th_mbps, prb_used, bler, latency_ms)
            VALUES(?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
            """,
            (
                ts,
                str(item["plmn"]),
                int(item["sst"]),
                normalize_sd(item["sd"]),
                int(sample.get("ue_count", 0)),
                sample.get("dl_th_mbps"),
                sample.get("ul_th_mbps"),
            ),
        )
        insert_slice_total_throughput(conn, ts, {**item, **sample})
        for ue_sample in [s for s in ue_samples if s["slice_key"] == key]:
            conn.execute(
              """
              INSERT INTO ue_slice_throughput(ts_ms, plmn, sst, sd, ue_id, rnti, dl_th_mbps, ul_th_mbps)
              VALUES(?, ?, ?, ?, ?, ?, ?, ?)
              """,
              (
                  ts,
                  str(item["plmn"]),
                  int(item["sst"]),
                  normalize_sd(item["sd"]),
                  ue_sample["ue_id"],
                  ue_sample.get("rnti"),
                  ue_sample.get("dl_th_mbps"),
                  ue_sample.get("ul_th_mbps"),
              ),
            )
    conn.commit()


def run_once(cfg: dict, throughput: list[dict] | None = None) -> None:
    with connect_db(cfg["db_path"]) as conn:
        init_schema(conn)
        seed_catalog_state(conn, cfg["slice_catalog"], throughput)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    prev = {}
    while True:
        throughput, prev = sample_tun_throughput(cfg, prev)
        run_once(cfg, throughput)
        if args.once:
            return
        time.sleep(1)


if __name__ == "__main__":
    main()
