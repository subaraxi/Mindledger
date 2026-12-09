"""One function, ask_json(), with two interchangeable backends and a disk cache.

Backends
  claude-cli  : runs the installed `claude -p` with --json-schema (uses your Claude plan, no API key)
  anthropic   : the official Anthropic Python SDK with structured outputs (needs credentials)

Every answer is cached under data/cache/<sha256>.json, keyed by backend, model,
prompt and schema. Re-running the pipeline costs nothing and gives identical
results; change the prompt and only the changed calls run again.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"
_cost_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


class UsageLimit(LLMError):
    """The Claude plan's usage window is used up. Retrying now cannot succeed."""


class LLM:
    def __init__(self, backend: str = "claude-cli", model: str = DEFAULT_MODEL, cache_dir: Path = Path("data/cache"),
                 cost_log: Path = Path("data/costs.jsonl"), effort: str = "high"):
        self.backend, self.model, self.effort = backend, model, effort
        self.cache_dir, self.cost_log = cache_dir, cost_log
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cost_log.parent.mkdir(parents=True, exist_ok=True)
        self._client = None

    # ------------------------------------------------------------------ public
    def ask_json(self, system: str, prompt: str, schema: dict, label: str = "") -> dict:
        key = hashlib.sha256(
            json.dumps([self.backend, self.model, self.effort, system, prompt, schema], sort_keys=True).encode()
        ).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text())["output"]
        last_err = None
        for attempt in range(3):
            try:
                t0 = time.time()
                output, cost = (self._cli if self.backend == "claude-cli" else self._sdk)(system, prompt, schema)
                self._log(label, cost, time.time() - t0)
                cached.write_text(json.dumps({"label": label, "model": self.model, "output": output}, ensure_ascii=False))
                return output
            except UsageLimit:
                raise
            except (LLMError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(5 * (attempt + 1))
        raise LLMError(f"{label}: failed after 3 attempts: {last_err}")

    # ---------------------------------------------------------------- backends
    def _cli(self, system: str, prompt: str, schema: dict):
        cmd = [
            "claude", "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(schema),
            "--model", self.model,
            "--effort", self.effort,
            "--system-prompt", system,
            "--tools", "",                 # no tools: the model only reads and answers
            "--setting-sources", "",       # ignore local settings, hooks and CLAUDE.md
            "--no-session-persistence",
        ]
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900)
        if '"usage_limit_reached"' in proc.stdout:
            raise UsageLimit(json.loads(proc.stdout).get("result", "usage limit reached"))
        if proc.returncode != 0:
            raise LLMError(f"claude -p exit {proc.returncode}: {proc.stderr[-500:] or proc.stdout[-500:]}")
        d = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
        if d.get("api_error") == "usage_limit_reached":
            raise UsageLimit(str(d.get("result")))
        if d.get("is_error") or d.get("structured_output") is None:
            raise LLMError(f"claude -p returned no structured output: {str(d.get('result'))[:300]}")
        return d["structured_output"], d.get("total_cost_usd")

    def _sdk(self, system: str, prompt: str, schema: dict):
        try:
            import anthropic
        except ImportError as e:
            raise SystemExit("backend 'anthropic' needs: pip install anthropic") from e
        if self._client is None:
            self._client = anthropic.Anthropic()
        with self._client.messages.stream(
            model=self.model,
            max_tokens=64000,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise LLMError("model refused this chunk")
        if msg.stop_reason == "max_tokens":
            raise LLMError("output hit max_tokens; use smaller chunks")
        text = next(b.text for b in msg.content if b.type == "text")
        return json.loads(text), None

    # ------------------------------------------------------------------- costs
    def _log(self, label: str, cost, seconds: float):
        with _cost_lock, self.cost_log.open("a") as f:
            f.write(json.dumps({"label": label, "backend": self.backend, "model": self.model,
                                "cost_usd": cost, "seconds": round(seconds, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
