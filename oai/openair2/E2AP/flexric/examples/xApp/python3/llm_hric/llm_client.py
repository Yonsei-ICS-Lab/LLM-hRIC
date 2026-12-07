import copy
import glob
import json
import importlib.metadata
import os
import re
import time
import urllib.request


class LLMClient:
    def complete(self, prompt: str) -> dict:
        raise NotImplementedError


def _close_truncated_json(text: str) -> str | None:
    stack = []
    in_string = False
    escaped = False
    pairs = {"}": "{", "]": "["}
    closers = {"{": "}", "[": "]"}
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in closers:
            stack.append(char)
        elif char in pairs:
            if not stack or stack[-1] != pairs[char]:
                return None
            stack.pop()
    if in_string or not stack:
        return None
    return text + "".join(closers[char] for char in reversed(stack))


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    last_error = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
        repaired = _close_truncated_json(candidate)
        if repaired is not None:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError as exc:
                last_error = exc
    excerpt = text[:800].replace("\n", "\\n")
    raise ValueError(f"LLM output is not valid JSON: {last_error}; excerpt={excerpt}")


def _normalize_max_memory(max_memory):
    if not isinstance(max_memory, dict):
        return max_memory
    normalized = {}
    for key, value in max_memory.items():
        normalized[int(key) if isinstance(key, str) and key.isdigit() else key] = value
    return normalized


def _torch_dtype_value(torch, torch_dtype):
    if torch_dtype in (None, "auto"):
        return torch.bfloat16 if torch.cuda.is_available() else None
    return getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype


def _build_transformers_model_kwargs(torch, transformers, *, torch_dtype="auto", device_map="auto", quantization=None, max_memory=None, offload_folder=None, bnb_cpu_offload=False, trust_remote_code=False, local_files_only=False):
    kwargs = {"trust_remote_code": trust_remote_code, "local_files_only": local_files_only}
    dtype = _torch_dtype_value(torch, torch_dtype)
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    if device_map:
        kwargs["device_map"] = device_map
    if max_memory:
        kwargs["max_memory"] = _normalize_max_memory(max_memory)
    if offload_folder:
        kwargs["offload_folder"] = offload_folder

    quant = str(quantization or "").lower().replace("-", "").replace("_", "")
    if quant in ("4bit", "bnb4bit", "nf4"):
        try:
            importlib.metadata.version("bitsandbytes")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                "bitsandbytes is required for 4bit quantization. "
                "Install it in the Python environment running llm_guidance_service "
                "or set llm.quantization to none/8bit and adjust the model memory settings."
            ) from exc
        if not hasattr(transformers, "BitsAndBytesConfig"):
            raise RuntimeError("4-bit quantization requires transformers BitsAndBytesConfig")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype or torch.bfloat16,
        )
    elif quant in ("8bit", "bnb8bit"):
        try:
            importlib.metadata.version("bitsandbytes")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                "bitsandbytes is required for 8bit quantization. "
                "Install it in the Python environment running llm_guidance_service "
                "or set llm.quantization to none and adjust the model memory settings."
            ) from exc
        if not hasattr(transformers, "BitsAndBytesConfig"):
            raise RuntimeError("8-bit quantization requires transformers BitsAndBytesConfig")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=bool(bnb_cpu_offload),
        )
    elif quant in ("", "none", "false"):
        pass
    else:
        raise ValueError(f"unsupported transformers quantization {quantization}")
    return kwargs


class MockLLMClient(LLMClient):
    def __init__(self, fallback_reason: str | None = None):
        self.fallback_reason = fallback_reason

    def complete(self, prompt: str) -> dict:
        preferred_ratio = {}
        objective = "mock guidance: prioritize first configured slice"
        try:
            request = json.loads(prompt)
            slices = request.get("slice_catalog", [])
            compact_keys = request.get("slices", [])
            intent = str(request.get("intent", "")).lower()
            keys = [str(item["key"]) for item in slices if isinstance(item, dict) and "key" in item]
            keys.extend(str(key) for key in compact_keys if str(key) not in keys)
            if keys:
                priority = None
                for item in slices:
                    if not isinstance(item, dict):
                        continue
                    sd = str(item.get("sd", "")).lower().replace("0x", "")
                    key = str(item.get("key", ""))
                    if f"0x{sd}" in intent or sd in intent:
                        priority = key
                        break
                if priority is None:
                    for key in keys:
                        sd = key.split(":", 1)[-1].lower()
                        if f"0x{sd}" in intent or sd in intent:
                            priority = key
                            break
                if priority is None:
                    priority = keys[0]
                    preferred_ratio[priority] = 60
                    rest = 40
                else:
                    preferred_ratio[priority] = 70
                    rest = 30
                    objective = f"mock guidance: prioritize slice {priority}"
                others = [key for key in keys if key != priority]
                if others:
                    share = rest // len(others)
                    for key in others:
                        preferred_ratio[key] = share
        except Exception:
            intent = prompt.lower()
            keys = []
            for key in re.findall(r"\b\d+:[0-9a-fA-F]{6}\b", prompt):
                if key not in keys:
                    keys.append(key)
            if keys:
                priority = None
                for key in keys:
                    sd = key.split(":", 1)[-1].lower()
                    if f"0x{sd}" in intent or sd in intent:
                        priority = key
                        break
                priority = priority or keys[0]
                preferred_ratio = {priority: 70}
                others = [key for key in keys if key != priority]
                if others:
                    share = 30 // len(others)
                    for key in others:
                        preferred_ratio[key] = share
                objective = f"mock guidance: prioritize slice {priority}"
            else:
                preferred_ratio = {}
        return {
            "control_type": "prb",
            "objective": f"{objective}; fallback_reason={self.fallback_reason}" if self.fallback_reason else objective,
            "preferred_ratio": preferred_ratio,
            "bounds": {
                key: {"min_prb": max(0, value - 15), "max_prb": min(100, value + 15)}
                for key, value in preferred_ratio.items()
            },
            "constraints": {"min_prb": 0, "max_prb": 100, "sum_prb_lte": 100},
            "prompt_excerpt": prompt[:160],
        }


class OpenAICompatibleClient(LLMClient):
    def __init__(self, base_url: str, api_key_env: str, model: str, temperature: float = 0.0, timeout_s: int = 10,
                 reasoning_effort: str | None = None, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.reasoning_effort = reasoning_effort  # reasoning models (e.g. DeepSeek V4): low|high|max
        self.api_key = api_key or os.getenv(api_key_env, "")  # llm.api_key in config, else the env var
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s

    def complete(self, prompt: str) -> dict:
        request = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": "Return only JSON guidance for an O-RAN near-RT controller."},
                {"role": "user", "content": prompt},
            ],
        }
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(request).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        return _extract_json(content)


class TransformersClient(LLMClient):
    def __init__(
        self,
        model_name: str,
        processor_name: str | None = None,
        model_class: str = "AutoModelForMultimodalLM",
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        max_time_s: float | None = None,
        temperature: float = 0.0,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        quantization: str | None = None,
        max_memory: dict | None = None,
        offload_folder: str | None = None,
        bnb_cpu_offload: bool = False,
    ):
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise RuntimeError("transformers provider requires installed torch and transformers packages") from exc

        self.torch = torch
        self.transformers = transformers
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_time_s = max_time_s
        self.temperature = temperature
        common_kwargs = {"trust_remote_code": trust_remote_code, "local_files_only": local_files_only}
        model_kwargs = _build_transformers_model_kwargs(
            torch,
            transformers,
            torch_dtype=torch_dtype,
            device_map=device_map,
            quantization=quantization,
            max_memory=max_memory,
            offload_folder=offload_folder,
            bnb_cpu_offload=bnb_cpu_offload,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

        self.processor = transformers.AutoProcessor.from_pretrained(processor_name or model_name, **common_kwargs)
        model_cls = getattr(transformers, model_class, None)
        if model_cls is None:
            if model_class == "AutoModelForMultimodalLM" and hasattr(transformers, "AutoModelForCausalLM"):
                model_cls = transformers.AutoModelForCausalLM
            else:
                raise RuntimeError(f"transformers has no model class {model_class}")
        self.model = model_cls.from_pretrained(model_name, **model_kwargs)
        self.model.eval()

    def _format_prompt(self, prompt: str) -> str:
        system = "Return only JSON guidance for an O-RAN near-RT controller."
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        if hasattr(self.processor, "apply_chat_template"):
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"{system}\n\n{prompt}\n\nJSON:"

    def complete(self, prompt: str) -> dict:
        text = self._format_prompt(prompt)
        inputs = self.processor(text=text, return_tensors="pt")
        target_device = getattr(self.model, "device", None)
        if target_device is None:
            try:
                target_device = next(self.model.parameters()).device
            except StopIteration:
                target_device = None
        if target_device is not None and str(target_device) != "meta":
            inputs = {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "temperature": self.temperature if self.temperature > 0 else None,
            "max_time": self.max_time_s,
        }
        gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
        with self.torch.no_grad():
            output = self.model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated = output[0][prompt_len:] if prompt_len else output[0]
        decoder = getattr(self.processor, "decode", None)
        if decoder is None and hasattr(self.processor, "tokenizer"):
            decoder = getattr(self.processor.tokenizer, "decode", None)
        if decoder is None:
            raise RuntimeError("transformers processor has no decode method")
        content = decoder(generated, skip_special_tokens=True)
        return _extract_json(content)


class ReplayLLMClient(LLMClient):
    """Answers v1 prompts with logged decisions of another LLM (llm.backends.*.exchange_log files)
    instead of calling it: same intent direction, nearest floor, then the nearest network state
    (newest window, per-slice throughput and PRB share). Used to train without API calls; the
    recorded call latency is replayed so guidance timing matches the original backend."""

    _INTENT = re.compile(r" Intent: (.*?)\. Slice keys: ", re.S)
    _STATE = re.compile(r"\(oldest first\): (\[.*\])\. Calibrated policy constraints", re.S)
    _PRIORITY = re.compile(r"prioriti[sz]e slice (0x[0-9a-fA-F]+|\d+:[0-9a-fA-F]+)")
    _PROTECTED = re.compile(r"slice (0x[0-9a-fA-F]+|\d+:[0-9a-fA-F]+)\D*?(?:at or )?above ([\d.]+)")

    def __init__(self, log_glob: str, ts_from_ms: int = 0, ts_to_ms: int = 2**62, replay_latency: bool = True,
                 max_latency_s: float = 9.0):
        self.replay_latency = replay_latency
        self.max_latency_s = max_latency_s
        self.records = []
        for path in sorted(glob.glob(log_glob)):
            with open(path) as handle:
                for line in handle:
                    rec = json.loads(line)
                    action = (rec.get("raw_output") or {}).get("action") or {}
                    if (rec.get("status") != "published" or rec.get("prompt_version") != "v1"
                            or not isinstance(action.get("prb_ratio"), dict)
                            or not ts_from_ms <= int(rec.get("ts_ms", 0)) <= ts_to_ms):
                        continue
                    ctx = rec.get("policy_context") or {}
                    rec["_key"] = (ctx.get("priority_slice"), ctx.get("protected_slice"))
                    rec["_floor"] = float(ctx.get("sla_floor_mbps") or 0)
                    rec["_features"] = self._features(rec.get("state") or [])
                    self.records.append(rec)
        if not self.records:
            raise RuntimeError(f"replay LLM: no usable v1 decisions in {log_glob}")
        self.last_source_ts_ms = None

    @staticmethod
    def _slice_key(token: str) -> str:
        return f"1:{token[2:].lower()}" if token.lower().startswith("0x") else token.lower()

    @staticmethod
    def _features(state: list) -> dict | None:
        for window in reversed(state):
            if window.get("available"):
                return {item.get("k"): (float(item.get("dl") or 0), float(item.get("prb_share") or 0))
                        for item in window.get("slices", [])}
        return None

    def _match(self, intent: str, state: list) -> dict:
        prio, prot = self._PRIORITY.search(intent), self._PROTECTED.search(intent)
        pool = []
        if prio and prot:
            key = (self._slice_key(prio.group(1)), self._slice_key(prot.group(1)))
            floor = float(prot.group(2))
            pool = [rec for rec in self.records if rec["_key"] == key]
        if not pool:
            pool = [rec for rec in self.records if rec.get("intent") == intent] or self.records
            floor = None
        if floor is not None:
            best_floor = min(abs(rec["_floor"] - floor) for rec in pool)
            pool = [rec for rec in pool if abs(rec["_floor"] - floor) <= best_floor + 1e-9]
        query = self._features(state)
        candidates = [rec for rec in pool if rec["_features"]] if query else []
        if not candidates:
            return pool[len(pool) // 2]

        def distance(rec):
            total = 0.0
            for key, (dl, share) in query.items():
                ref = rec["_features"].get(key, (0.0, 0.0))
                total += abs(dl - ref[0]) / 10.0 + abs(share - ref[1]) * 10.0
            return total
        return min(candidates, key=distance)

    def complete(self, prompt: str) -> dict:
        intent_match, state_match = self._INTENT.search(prompt), self._STATE.search(prompt)
        if not intent_match:
            raise ValueError("replay LLM supports v1 prompts only")
        state = json.loads(state_match.group(1)) if state_match else []
        rec = self._match(intent_match.group(1), state)
        self.last_source_ts_ms = rec.get("ts_ms")
        if self.replay_latency:
            time.sleep(min(self.max_latency_s, float(rec.get("latency_s") or 0)))
        return copy.deepcopy(rec["raw_output"])


def make_llm_client(cfg: dict) -> LLMClient:
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "mock")
    require_real_model = bool(llm_cfg.get("require_real_model", False))
    if provider == "mock":
        if require_real_model:
            raise RuntimeError("llm.require_real_model=true but provider=mock")
        print("LLM provider=mock model=mock-llm", flush=True)
        return MockLLMClient()
    if provider == "replay":
        print(f"LLM provider=replay log={llm_cfg['replay_log']}", flush=True)
        return ReplayLLMClient(
            llm_cfg["replay_log"],
            int(llm_cfg.get("replay_from_ms", 0)),
            int(llm_cfg.get("replay_to_ms", 2**62)),
            bool(llm_cfg.get("replay_latency", True)),
        )
    if provider in ("openai", "api", "openai-compatible"):
        print(f"LLM provider={provider} model={llm_cfg['model']} base_url={llm_cfg['base_url']}", flush=True)
        return OpenAICompatibleClient(
            llm_cfg["base_url"],
            llm_cfg.get("api_key_env", "OPENAI_API_KEY"),
            llm_cfg["model"],
            float(llm_cfg.get("temperature", 0.0)),
            int(llm_cfg.get("timeout_s", 10)),
            llm_cfg.get("reasoning_effort"),
            llm_cfg.get("api_key"),
        )
    if provider in ("transformers", "huggingface", "hf"):
        try:
            client = TransformersClient(
                llm_cfg["model"],
                llm_cfg.get("processor_model"),
                llm_cfg.get("model_class", "AutoModelForMultimodalLM"),
                llm_cfg.get("device_map", "auto"),
                llm_cfg.get("torch_dtype", "auto"),
                int(llm_cfg.get("max_new_tokens", 512)),
                float(llm_cfg["max_time_s"]) if llm_cfg.get("max_time_s") is not None else None,
                float(llm_cfg.get("temperature", 0.0)),
                bool(llm_cfg.get("trust_remote_code", False)),
                bool(llm_cfg.get("local_files_only", False)),
                llm_cfg.get("quantization"),
                llm_cfg.get("max_memory"),
                llm_cfg.get("offload_folder"),
                bool(llm_cfg.get("bnb_cpu_offload", False)),
            )
            print(f"LLM provider=transformers model={llm_cfg['model']} client=TransformersClient", flush=True)
            return client
        except Exception as exc:
            if llm_cfg.get("allow_fallback", False) and not require_real_model:
                print(f"LLM provider=transformers model={llm_cfg.get('model')} fallback=mock reason={exc}", flush=True)
                return MockLLMClient(fallback_reason=str(exc))
            raise
    raise ValueError(f"unsupported llm provider {provider}")
