#!/usr/bin/env python3

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path


PYTHON3_DIR = Path(__file__).resolve().parent
if str(PYTHON3_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON3_DIR))

from llm_hric.config import load_config
from llm_hric.ric_sm_db_writer import RicSmDbWriter


LOG = logging.getLogger("xapp_mac_rlc_pdcp_gtp_moni")


def _swig_len(seq) -> int:
    try:
        return len(seq)
    except TypeError:
        return 0


def _latency_us(ind) -> float:
    t_now_us = time.time_ns() / 1000.0
    return t_now_us - float(getattr(ind, "tstamp", 0) or 0)


def make_callbacks(ric, writer: RicSmDbWriter, collection_period_ms: int = 1000):
    # This is a RIC-side observation throttle. It does not alter the gNB slot,
    # scheduler, PHY, or MAC execution period.
    collection_period_ns = max(1, int(collection_period_ms)) * 1_000_000

    def sample_due(callback) -> bool:
        now_ns = time.monotonic_ns()
        if now_ns - callback.last_sample_ns < collection_period_ns:
            return False
        callback.last_sample_ns = now_ns
        return True

    class MACCallback(ric.mac_cb):
        def __init__(self):
            ric.mac_cb.__init__(self)
            self.last_sample_ns = 0

        def handle(self, ind):
            try:
                if not sample_due(self):
                    return
                count = _swig_len(ind.ue_stats)
                if count == 0:
                    return
                writer.observe_mac(ind)
                LOG.info("MAC indication ue=%d latency=%.0f us", count, _latency_us(ind))
            except Exception:
                LOG.exception("MAC callback failed")

    class RLCCallback(ric.rlc_cb):
        def __init__(self):
            ric.rlc_cb.__init__(self)
            self.last_sample_ns = 0

        def handle(self, ind):
            try:
                if not sample_due(self):
                    return
                count = _swig_len(ind.rb_stats)
                if count == 0:
                    return
                writer.observe_bearers("rlc", ind)
                LOG.info("RLC indication rb=%d latency=%.0f us", count, _latency_us(ind))
            except Exception:
                LOG.exception("RLC callback failed")

    class PDCPCallback(ric.pdcp_cb):
        def __init__(self):
            ric.pdcp_cb.__init__(self)
            self.last_sample_ns = 0

        def handle(self, ind):
            try:
                if not sample_due(self):
                    return
                count = _swig_len(ind.rb_stats)
                if count == 0:
                    return
                writer.observe_bearers("pdcp", ind)
                LOG.info("PDCP indication rb=%d latency=%.0f us", count, _latency_us(ind))
            except Exception:
                LOG.exception("PDCP callback failed")

    class GTPCallback(ric.gtp_cb):
        def __init__(self):
            ric.gtp_cb.__init__(self)
            self.last_sample_ns = 0

        def handle(self, ind):
            try:
                if not sample_due(self):
                    return
                count = _swig_len(ind.gtp_stats)
                if count == 0:
                    return
                writer.observe_gtp(ind)
                LOG.info("GTP indication tunnel=%d latency=%.0f us", count, _latency_us(ind))
            except Exception:
                LOG.exception("GTP callback failed")

    return MACCallback, RLCCallback, PDCPCallback, GTPCallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FlexRIC MAC/RLC/PDCP/GTP monitor writer for LLM-hRIC")
    parser.add_argument("--config", default=str(PYTHON3_DIR / "llm_hric" / "config.yaml"))
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--period-ms", type=int, default=None)
    parser.add_argument("--subscription-interval-ms", type=int, choices=(1, 2, 5, 10), default=None)
    parser.add_argument("--ric-host", default="127.0.0.1")
    parser.add_argument("--ric-xapp-port", type=int, default=36422)
    parser.add_argument("--connect-timeout-s", type=int, default=120)
    parser.add_argument("--sm-dir", default=None, help="FlexRIC service-model plugin directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("XAPP_DURATION", "-1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    summary_period_ms = args.period_ms or int(cfg.get("monitor", {}).get("summary_period_ms", 100))
    writer = RicSmDbWriter(cfg, db_path=args.db_path, period_ms=summary_period_ms)
    subscription_interval_ms = args.subscription_interval_ms or int(
        cfg.get("monitor", {}).get("subscription_interval_ms", 10)
    )

    LOG.info(
        "Connecting to nearRT-RIC xApp endpoint %s:%d via FlexRIC SCTP/E42 SDK (SM interval=%d ms, summary=%d ms)",
        args.ric_host,
        args.ric_xapp_port,
        subscription_interval_ms,
        summary_period_ms,
    )

    import xapp_sdk as ric

    interval_by_ms = {
        1: ric.Interval_ms_1,
        2: ric.Interval_ms_2,
        5: ric.Interval_ms_5,
        10: ric.Interval_ms_10,
    }
    if subscription_interval_ms not in interval_by_ms:
        raise ValueError("FlexRIC internal SM interval must be one of 1, 2, 5, or 10 ms")
    # The E2 subscription interval controls indication reporting only; it is not
    # a request to change any RAN processing or scheduling cycle.
    report_interval = interval_by_ms[subscription_interval_ms]

    MACCallback, RLCCallback, PDCPCallback, GTPCallback = make_callbacks(ric, writer, summary_period_ms)

    # The SWIG SDK parses the process argv internally. Replace the monitor's
    # application arguments with FlexRIC arguments after argparse consumed them.
    sys.argv = [sys.argv[0]] + (["-p", args.sm_dir] if args.sm_dir else [])
    ric.init()
    stop_event = threading.Event()

    def request_stop(signum, _frame):
        LOG.info("Received signal %d; stopping FlexRIC SM monitor", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    conn = ric.conn_e2_nodes()
    if len(conn) == 0:
        raise RuntimeError("no E2 node connected")

    for i in range(0, len(conn)):
        LOG.info("Global E2 Node [%d]: PLMN MCC=%s MNC=%s", i, conn[i].id.plmn.mcc, conn[i].id.plmn.mnc)

    mac_hndlr = []
    rlc_hndlr = []
    pdcp_hndlr = []
    gtp_hndlr = []
    callback_refs = []
    try:
        for i in range(0, len(conn)):
            cb = MACCallback()
            callback_refs.append(cb)
            mac_hndlr.append(ric.report_mac_sm(conn[i].id, report_interval, cb))
            time.sleep(1)
        for i in range(0, len(conn)):
            cb = RLCCallback()
            callback_refs.append(cb)
            rlc_hndlr.append(ric.report_rlc_sm(conn[i].id, report_interval, cb))
            time.sleep(1)
        for i in range(0, len(conn)):
            cb = PDCPCallback()
            callback_refs.append(cb)
            pdcp_hndlr.append(ric.report_pdcp_sm(conn[i].id, report_interval, cb))
            time.sleep(1)
        for i in range(0, len(conn)):
            cb = GTPCallback()
            callback_refs.append(cb)
            gtp_hndlr.append(ric.report_gtp_sm(conn[i].id, report_interval, cb))
            time.sleep(1)

        LOG.info("FlexRIC SM monitor is writing LLM-hRIC DB at %s", writer.db_path)
        while not stop_event.wait(1.0):
            pass
    except KeyboardInterrupt:
        LOG.info("Stopping FlexRIC SM monitor")
    finally:
        for h in mac_hndlr:
            ric.rm_report_mac_sm(h)
        for h in rlc_hndlr:
            ric.rm_report_rlc_sm(h)
        for h in pdcp_hndlr:
            ric.rm_report_pdcp_sm(h)
        for h in gtp_hndlr:
            ric.rm_report_gtp_sm(h)
        writer.close()
        while not ric.try_stop():
            time.sleep(0.01)

    LOG.info("FlexRIC SM monitor finished")


if __name__ == "__main__":
    main()
