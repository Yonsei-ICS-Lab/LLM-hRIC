import json
import socket
import time
import uuid


class RcActuatorError(RuntimeError):
    def __init__(self, message, response=None):
        super().__init__(message)
        self.response = response or {}


def apply_policy(socket_path: str, policy_file: str, timeout_s: float = 5.0, *, request_id=None) -> dict:
    traced = request_id is not None
    request_id = request_id or uuid.uuid4().hex
    request = {"request_id": request_id, "policy_file": policy_file}
    if traced:
        request["control_id"] = request_id
    started = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_s)
        client.connect(socket_path)
        client.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8"))
        chunks = []
        while True:
            chunk = client.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
        received_ns = time.monotonic_ns()
        received_wall_ns = time.time_ns()
    if not chunks:
        raise RcActuatorError("RC actuator closed without a response")
    response = json.loads(b"".join(chunks).split(b"\n", 1)[0].decode("utf-8"))
    if response.get("request_id") != request_id:
        raise RcActuatorError("RC actuator response request_id mismatch")
    response["t5_ns"] = received_ns
    response["t5_wall_ns"] = received_wall_ns
    response["client_latency_ms"] = (time.monotonic() - started) * 1000.0
    if not response.get("success", False):
        raise RcActuatorError(str(response.get("error", "RC control failed")), response)
    return response
