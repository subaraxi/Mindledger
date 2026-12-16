"""One function, ask_json(), with pluggable CLI adapters, automatic failover, and a disk cache.

Backends
  auto        : picks the first available CLI in fallback order (default: agy-cli,codex-cli,claude-cli)
  claude-cli  : runs `claude -p --output-format json --json-schema ...` (never passes --bare; keeps OAuth)
  agy-cli     : runs `agy --output-format json --disable-slash-commands --model ... --json-schema ... -p ...`
  codex-cli   : runs `codex exec --skip-git-repo-check --sandbox read-only -m ... --output-schema ... -o ... -`
  custom-cli  : runs a template from --cli-cmd or MINDLEDGER_CLI_CMD with {prompt_file}, {schema_file},
                {output_file}, and {model} placeholders
  anthropic   : the official Anthropic Python SDK with structured outputs (needs credentials)

Every answer is cached under data/cache/<sha256>.json, keyed by backend, model,
prompt and schema. Re-running the pipeline costs nothing and gives identical
results; change the prompt and only the changed calls run again.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_AGY_MODEL = "claude-opus-5-5-high"
DEFAULT_CODEX_MODEL = "default"
DEFAULT_CUSTOM_MODEL = "custom"

CONCRETE_BACKENDS = ("claude-cli", "agy-cli", "codex-cli", "custom-cli", "anthropic")
BACKENDS = ("auto",) + CONCRETE_BACKENDS
DEFAULT_AUTO_ORDER = ("agy-cli", "codex-cli", "claude-cli")

_QUOTA_MARKERS = (
    "usage_limit_reached",
    "usage limit",
    "limit reached",
    "quota",
    "rate_limit",
    "rate limit",
    "resource_exhausted",
    "too many requests",
    "status 429",
    "http 429",
)

_FAILOVER_MARKERS = (
    "not logged in",
    "login required",
    "please log in",
    "authentication",
    "unauthenticated",
    "unauthorized",
    "invalid api key",
    "expired token",
    "deprecated",
    "model_not_found",
    "model not found",
    "no longer supported",
    "command not found",
)

_SHELL_META = ("|", ">", "<", "&&", "||", ";")
_MAX_ARGV_PROMPT_BYTES = 100_000
_cost_lock = threading.Lock()


def default_model_for(backend: str) -> str:
    if backend == "agy-cli":
        return DEFAULT_AGY_MODEL
    if backend == "codex-cli":
        return DEFAULT_CODEX_MODEL
    if backend == "custom-cli":
        return DEFAULT_CUSTOM_MODEL
    return DEFAULT_MODEL


def parse_fallback_specs(raw: list[str] | tuple[str, ...] | str | None) -> tuple[list[str], dict[str, str]]:
    """Parse fallback entries, supporting optional 'backend:model' syntax."""
    if not raw:
        return [], {}
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[str] = []
    models: dict[str, str] = {}
    for item in items:
        token = str(item).strip()
        if not token:
            continue
        if ":" in token:
            name, mod = token.split(":", 1)
            name, mod = name.strip(), mod.strip()
        else:
            name, mod = token, ""
        if not name or name == "auto":
            continue
        if name not in CONCRETE_BACKENDS:
            raise ValueError(f"unknown fallback backend: {name!r} (valid: {', '.join(CONCRETE_BACKENDS)})")
        if mod:
            models[name] = mod
        if name not in out:
            out.append(name)
    return out, models


def parse_fallback(raw: list[str] | tuple[str, ...] | str | None) -> list[str]:
    names, _ = parse_fallback_specs(raw)
    return names


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / name
    if local_bin.is_file():
        return str(local_bin)
    return None


def _is_backend_available(backend: str, cli_cmd: str | None = None) -> bool:
    if backend == "agy-cli":
        return _find_binary("agy") is not None
    if backend == "codex-cli":
        return _find_binary("codex") is not None
    if backend == "claude-cli":
        return _find_binary("claude") is not None
    if backend == "custom-cli":
        return bool(cli_cmd or os.environ.get("MINDLEDGER_CLI_CMD"))
    if backend == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    return False


def _parse_json_output(stdout: str) -> dict:
    s = stdout.strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
            if isinstance(d, dict):
                return d
        except json.JSONDecodeError:
            pass
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
                if isinstance(d, dict):
                    return d
            except json.JSONDecodeError:
                continue
    return {}


def _classify_cli_failure(label: str, returncode: int, err_text: str) -> LLMError:
    lower = err_text.lower()
    if returncode == 2 or any(m in lower for m in _QUOTA_MARKERS):
        return UsageLimit(err_text or f"{label} usage limit reached")
    if any(m in lower for m in _FAILOVER_MARKERS):
        return FailoverError(f"{label} unavailable/auth error: {err_text}")
    return LLMError(f"{label} exit {returncode}: {err_text}")


def _combine_prompt(system: str, prompt: str) -> str:
    return f"{system.strip()}\n\n{prompt}" if system.strip() else prompt


class LLMError(RuntimeError):
    pass


class FailoverError(LLMError):
    """Backend cannot serve this call (quota, rate limit, auth, deprecation, or missing CLI)."""


class UsageLimit(FailoverError):
    """The plan's usage/quota window is used up. Retrying the same backend cannot succeed."""


class LLM:
    def __init__(
        self,
        backend: str = "claude-cli",
        model: str | None = None,
        cache_dir: Path = Path("data/cache"),
        cost_log: Path = Path("data/costs.jsonl"),
        effort: str = "high",
        fallback: list[str] | tuple[str, ...] | str | None = None,
        cli_cmd: str | None = None,
    ):
        self.effort = effort
        self.cache_dir, self.cost_log = cache_dir, cost_log
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cost_log.parent.mkdir(parents=True, exist_ok=True)
        self.cli_cmd = cli_cmd or os.environ.get("MINDLEDGER_CLI_CMD")
        self._explicit_model = model
        self._client = None
        self._state_lock = threading.Lock()

        fb_list, fb_models = parse_fallback_specs(fallback)
        self._fallback_models = fb_models
        if backend == "auto":
            candidates = fb_list if fb_list else list(DEFAULT_AUTO_ORDER)
            available = [b for b in candidates if _is_backend_available(b, self.cli_cmd)]
            self.chain = available if available else list(candidates)
        else:
            self.chain = [backend] + [b for b in fb_list if b != backend]

        self._chain_idx = 0
        self.backend = self.chain[0]
        self.model = model or self._fallback_models.get(self.backend) or default_model_for(self.backend)
        self.fallback = self.chain[1:]

    # ------------------------------------------------------------------ public
    def ask_json(self, system: str, prompt: str, schema: dict, label: str = "") -> dict:
        saw_usage_limit = False
        while True:
            with self._state_lock:
                idx = self._chain_idx
                backend = self.backend
                model = self.model

            key = hashlib.sha256(
                json.dumps([backend, model, self.effort, system, prompt, schema], sort_keys=True).encode()
            ).hexdigest()
            cached = self.cache_dir / f"{key}.json"
            if cached.exists():
                return json.loads(cached.read_text())["output"]

            runner = self._adapter_for(backend)
            last_err = None
            failover_err: FailoverError | None = None
            for attempt in range(3):
                try:
                    t0 = time.time()
                    output, cost = runner(model, system, prompt, schema)
                    self._log(label, backend, model, cost, time.time() - t0)
                    cached.write_text(
                        json.dumps({"label": label, "backend": backend, "model": model, "output": output}, ensure_ascii=False)
                    )
                    return output
                except FailoverError as e:
                    failover_err = e
                    break
                except (LLMError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                    last_err = e
                    time.sleep(5 * (attempt + 1))

            if failover_err is not None:
                saw_usage_limit = saw_usage_limit or isinstance(failover_err, UsageLimit)
                if self._advance_backend(idx, backend, model, label, str(failover_err)):
                    continue
                if saw_usage_limit:
                    raise UsageLimit(str(failover_err)) from failover_err
                raise failover_err

            raise LLMError(f"{label}: failed after 3 attempts on {backend}: {last_err}")

    def _adapter_for(self, backend: str):
        adapters = {
            "claude-cli": self._claude_cli,
            "agy-cli": self._agy_cli,
            "codex-cli": self._codex_cli,
            "custom-cli": self._custom_cli,
            "anthropic": self._sdk,
        }
        if backend not in adapters:
            raise LLMError(f"unknown backend: {backend}")
        return adapters[backend]

    def _advance_backend(self, failed_idx: int, from_backend: str, from_model: str, label: str, reason: str) -> bool:
        with self._state_lock:
            if self._chain_idx > failed_idx:
                return True  # another worker thread already switched
            if self._chain_idx + 1 >= len(self.chain):
                return False
            self._chain_idx += 1
            to_backend = self.chain[self._chain_idx]
            to_model = self._fallback_models.get(to_backend) or default_model_for(to_backend)
            self.backend = to_backend
            self.model = to_model
            self.fallback = self.chain[self._chain_idx + 1 :]
        self._log_failover(label, from_backend, from_model, to_backend, to_model, reason)
        return True

    # ---------------------------------------------------------------- adapters
    def _claude_cli(self, model: str, system: str, prompt: str, schema: dict):
        claude_bin = _find_binary("claude") or "claude"
        cmd = [
            claude_bin, "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(schema),
            "--model", model,
            "--effort", self.effort,
            "--system-prompt", system,
            "--tools", "",                 # no tools: the model only reads and answers
            "--setting-sources", "",       # ignore local settings, hooks and CLAUDE.md
            "--no-session-persistence",
        ]
        # Never pass --bare so OAuth session login keeps working.
        if len(prompt.encode("utf-8")) <= _MAX_ARGV_PROMPT_BYTES:
            cmd.append(prompt)
            run_kwargs = {"stdin": subprocess.DEVNULL}
        else:
            run_kwargs = {"input": prompt}
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, **run_kwargs)
        except FileNotFoundError as e:
            raise FailoverError(f"claude binary not found: {e}") from e

        d = _parse_json_output(proc.stdout)
        if '"usage_limit_reached"' in proc.stdout or d.get("api_error") == "usage_limit_reached":
            raise UsageLimit(str(d.get("result") or "usage limit reached"))
        err_text = str(d.get("result") or proc.stderr[-500:] or proc.stdout[-500:] or "").strip()
        if proc.returncode != 0:
            raise _classify_cli_failure("claude -p", proc.returncode, err_text)
        if d.get("is_error") or d.get("structured_output") is None:
            lower = err_text.lower()
            if any(m in lower for m in _QUOTA_MARKERS):
                raise UsageLimit(err_text)
            if any(m in lower for m in _FAILOVER_MARKERS):
                raise FailoverError(f"claude -p error: {err_text[:300]}")
            raise LLMError(f"claude -p returned no structured output: {err_text[:300]}")
        return d["structured_output"], d.get("total_cost_usd")

    def _agy_cli(self, model: str, system: str, prompt: str, schema: dict):
        agy_bin = _find_binary("agy") or "agy"
        full_prompt = _combine_prompt(system, prompt)
        cmd = [
            agy_bin,
            "--output-format", "json",
            "--disable-slash-commands",
            "--model", model,
            "--json-schema", json.dumps(schema),
            "-p", full_prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=900,
            )
        except FileNotFoundError as e:
            raise FailoverError(f"agy binary not found: {e}") from e

        d = _parse_json_output(proc.stdout)
        err_text = str(d.get("error") or proc.stderr[-500:] or proc.stdout[-500:] or "").strip()
        if proc.returncode != 0 or d.get("status") != "SUCCESS":
            raise _classify_cli_failure("agy -p", proc.returncode or 1, err_text)

        out = d.get("structured_output")
        if out is None and isinstance(d.get("response"), str):
            raw_resp = d["response"].strip()
            if raw_resp.startswith("{"):
                out = json.loads(raw_resp)
        if not isinstance(out, dict):
            raise LLMError(f"agy -p returned no structured output: {str(d.get('response'))[:300]}")
        return out, None

    def _codex_cli(self, model: str, system: str, prompt: str, schema: dict):
        codex_bin = _find_binary("codex") or "codex"
        full_prompt = _combine_prompt(system, prompt)
        with tempfile.TemporaryDirectory(prefix="mindledger-codex-") as tmp:
            schema_file = Path(tmp) / "schema.json"
            out_file = Path(tmp) / "output.json"
            schema_file.write_text(json.dumps(schema, ensure_ascii=False))
            cmd = [
                codex_bin, "exec",
                "--skip-git-repo-check",
                "--sandbox", "read-only",
            ]
            if model and model != DEFAULT_CODEX_MODEL:
                cmd += ["-m", model]
            cmd += [
                "--output-schema", str(schema_file),
                "-o", str(out_file),
                "-",
            ]
            try:
                proc = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True, timeout=900)
            except FileNotFoundError as e:
                raise FailoverError(f"codex binary not found: {e}") from e

            err_text = (proc.stderr[-500:] or proc.stdout[-500:] or "").strip()
            if proc.returncode != 0:
                raise _classify_cli_failure("codex exec", proc.returncode, err_text)

            raw_out = out_file.read_text().strip() if out_file.exists() else ""
            if raw_out:
                out = json.loads(raw_out)
            else:
                out = _parse_json_output(proc.stdout)
            if not isinstance(out, dict) or not out:
                raise LLMError(f"codex exec returned no structured output: {err_text[:300]}")
            return out, None

    def _custom_cli(self, model: str, system: str, prompt: str, schema: dict):
        template = self.cli_cmd or os.environ.get("MINDLEDGER_CLI_CMD")
        if not template:
            raise FailoverError("custom-cli requires --cli-cmd or MINDLEDGER_CLI_CMD")
        full_prompt = _combine_prompt(system, prompt)
        with tempfile.TemporaryDirectory(prefix="mindledger-custom-") as tmp:
            prompt_file = Path(tmp) / "prompt.txt"
            schema_file = Path(tmp) / "schema.json"
            output_file = Path(tmp) / "output.json"
            prompt_file.write_text(full_prompt)
            schema_file.write_text(json.dumps(schema, ensure_ascii=False))
            mapping = {
                "prompt_file": str(prompt_file),
                "schema_file": str(schema_file),
                "output_file": str(output_file),
                "model": model,
            }
            use_shell = any(tok in template for tok in _SHELL_META)
            try:
                if use_shell:
                    quoted = {k: shlex.quote(v) for k, v in mapping.items()}
                    proc = subprocess.run(
                        template.format(**quoted),
                        shell=True,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
                else:
                    cmd = [tok.format(**mapping) for tok in shlex.split(template)]
                    proc = subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=900,
                    )
            except FileNotFoundError as e:
                raise FailoverError(f"custom-cli binary not found: {e}") from e

            err_text = (proc.stderr[-500:] or proc.stdout[-500:] or "").strip()
            if proc.returncode != 0:
                raise _classify_cli_failure("custom-cli", proc.returncode, err_text)

            raw_out = output_file.read_text().strip() if output_file.exists() else ""
            if raw_out:
                out = json.loads(raw_out)
            else:
                d = _parse_json_output(proc.stdout)
                out = d.get("structured_output", d)
            if not isinstance(out, dict):
                raise LLMError(f"custom-cli returned no structured output: {err_text[:300]}")
            return out, None

    def _sdk(self, model: str, system: str, prompt: str, schema: dict):
        try:
            import anthropic
        except ImportError as e:
            raise FailoverError("backend 'anthropic' needs: pip install anthropic") from e
        if self._client is None:
            self._client = anthropic.Anthropic()
        with self._client.messages.stream(
            model=model,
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
    def _log(self, label: str, backend: str, model: str, cost, seconds: float):
        with _cost_lock, self.cost_log.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "label": label,
                        "backend": backend,
                        "model": model,
                        "cost_usd": cost,
                        "seconds": round(seconds, 1),
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                + "\n"
            )

    def _log_failover(self, label: str, from_backend: str, from_model: str, to_backend: str, to_model: str, reason: str):
        with _cost_lock, self.cost_log.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "event": "failover",
                        "label": label,
                        "from_backend": from_backend,
                        "from_model": from_model,
                        "to_backend": to_backend,
                        "to_model": to_model,
                        "reason": reason[:300],
                        "cost_usd": None,
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                + "\n"
            )
