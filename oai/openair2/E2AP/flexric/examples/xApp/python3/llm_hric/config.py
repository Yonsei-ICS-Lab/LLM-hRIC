import json
from pathlib import Path


def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path) if path else Path(__file__).with_name("config.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_llm_backend(cfg: dict, name: str | None = None) -> dict:
    """Select an LLM backend: cfg["llm"]["backends"][name] overrides the base llm settings (the base
    is the local model). name defaults to llm.backend. Returns cfg with the merged llm section and
    llm.backend set to the selected name."""
    llm = dict(cfg.get("llm", {}))
    backends = llm.pop("backends", {}) or {}
    name = name or llm.get("backend") or "default"
    if name != "default" and name not in backends:
        raise ValueError(f"unknown LLM backend {name!r}; configured: {sorted(backends)}")
    llm.update(backends.get(name, {}))
    llm["backend"] = name
    return {**cfg, "llm": llm}


SECRET_KEYS = ("api_key",)


def redact_secrets(obj):
    """Copy of a config with secrets (api_key) masked, for files written into result folders."""
    if isinstance(obj, dict):
        return {k: ("***" if k in SECRET_KEYS and v else redact_secrets(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_secrets(v) for v in obj]
    return obj


def normalize_sd(sd: str | int) -> str:
    if isinstance(sd, int):
        value = sd
    else:
        value = int(str(sd), 0)
    if value < 0 or value > 0xFFFFFF:
        raise ValueError(f"SD out of range: {sd}")
    return f"0x{value:06x}"


def slice_key(sst: int, sd: str | int) -> str:
    return f"{int(sst)}:{normalize_sd(sd)[2:]}"

