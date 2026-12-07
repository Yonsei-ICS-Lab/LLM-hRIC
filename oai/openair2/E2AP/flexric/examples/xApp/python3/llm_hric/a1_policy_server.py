import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .config import load_config
from .gui_state import upsert_a1_policy_summary
from .policy import now_ms
from .schema import connect_db, init_schema


def put_policy(conn, policy_id: str, payload: dict) -> int:
    cur = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM a1_policies WHERE policy_id = ?", (policy_id,))
    version = int(cur.fetchone()[0])
    ts_ms = now_ms()
    conn.execute("UPDATE a1_policies SET active = 0 WHERE policy_id = ?", (policy_id,))
    conn.execute(
        "INSERT INTO a1_policies(policy_id, version, ts_ms, payload_json, active) VALUES(?, ?, ?, ?, 1)",
        (policy_id, version, ts_ms, json.dumps(payload, sort_keys=True),),
    )
    upsert_a1_policy_summary(conn, policy_id, version, ts_ms, payload)
    conn.commit()
    return version


def get_active_policy(conn, policy_id: str) -> dict | None:
    cur = conn.execute(
        "SELECT version, ts_ms, payload_json FROM a1_policies WHERE policy_id = ? AND active = 1 ORDER BY version DESC LIMIT 1",
        (policy_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    payload = json.loads(row["payload_json"])
    payload["_version"] = row["version"]
    payload["_ts_ms"] = row["ts_ms"]
    return payload


def put_intent(conn, intent_id: str, payload: dict) -> int:
    intent = payload.get("intent")
    if not isinstance(intent, str) or not intent.strip():
        raise ValueError("intent payload must include a non-empty intent string")
    cur = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM intent_inputs WHERE intent_id = ?", (intent_id,))
    version = int(cur.fetchone()[0])
    ts_ms = now_ms()
    normalized = dict(payload)
    normalized["intent_id"] = intent_id
    normalized["intent"] = intent.strip()
    normalized.setdefault("valid_for_ms", 1000)
    conn.execute("UPDATE intent_inputs SET active = 0 WHERE intent_id = ?", (intent_id,))
    conn.execute(
        """
        INSERT INTO intent_inputs(intent_id, version, ts_ms, payload_json, intent, active)
        VALUES(?, ?, ?, ?, ?, 1)
        """,
        (intent_id, version, ts_ms, json.dumps(normalized, sort_keys=True), normalized["intent"]),
    )
    conn.commit()
    return version


def get_active_intent(conn, intent_id: str) -> dict | None:
    cur = conn.execute(
        """
        SELECT version, ts_ms, payload_json
        FROM intent_inputs
        WHERE intent_id = ? AND active = 1
        ORDER BY version DESC
        LIMIT 1
        """,
        (intent_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    payload = json.loads(row["payload_json"])
    payload["_version"] = row["version"]
    payload["_ts_ms"] = row["ts_ms"]
    return payload


class A1Handler(BaseHTTPRequestHandler):
    db_path = ""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _resource_id(self, resource: str) -> str | None:
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if len(parts) == 3 and parts[0] == "a1-p" and parts[1] == resource:
            return parts[2]
        return None

    def do_POST(self) -> None:
        policy_id = self._resource_id("policies")
        intent_id = self._resource_id("intents")
        if policy_id is None and intent_id is None:
            self._send_json(404, {"error": "expected /a1-p/policies/{policy_id} or /a1-p/intents/{intent_id}"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with connect_db(self.db_path) as conn:
                init_schema(conn)
                if policy_id is not None:
                    payload.setdefault("policy_id", policy_id)
                    version = put_policy(conn, policy_id, payload)
                    self._send_json(200, {"policy_id": policy_id, "version": version, "status": "stored"})
                else:
                    payload.setdefault("intent_id", intent_id)
                    version = put_intent(conn, intent_id, payload)
                    self._send_json(200, {"intent_id": intent_id, "version": version, "status": "stored"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def do_GET(self) -> None:
        policy_id = self._resource_id("policies")
        intent_id = self._resource_id("intents")
        if policy_id is None and intent_id is None:
            self._send_json(404, {"error": "expected /a1-p/policies/{policy_id} or /a1-p/intents/{intent_id}"})
            return
        with connect_db(self.db_path) as conn:
            init_schema(conn)
            payload = get_active_policy(conn, policy_id) if policy_id is not None else get_active_intent(conn, intent_id)
        if payload is None:
            self._send_json(404, {"error": "resource not found"})
        else:
            self._send_json(200, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--db-path")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    A1Handler.db_path = args.db_path or cfg["db_path"]
    host = args.host or cfg["a1"]["host"]
    port = args.port or int(cfg["a1"]["port"])
    with connect_db(A1Handler.db_path) as conn:
        init_schema(conn)
    ThreadingHTTPServer((host, port), A1Handler).serve_forever()


if __name__ == "__main__":
    main()
