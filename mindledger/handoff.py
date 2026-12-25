"""Cross-AI handoff state (state.json / HANDOFF.md), read-only status discovery, and recheck runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import asr

DEFAULT_DATA = Path("data")
_INTERNAL_SUBDIRS = frozenset(
    {"cache", "audio", "raw", "transcripts", "claims", "ledger", "map", "answers"}
)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def default_serve_port(data_dir: Path) -> int:
    norm = Path(data_dir).as_posix().rstrip("/")
    return 8765 if norm in ("data", "./data", ".") else 8766


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_state(data_dir: Path) -> dict | None:
    p = data_dir / "state.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def render_handoff(state: dict) -> str:
    data_dir = state.get("data_dir", "data")
    channel = state.get("channel") or "(unknown channel)"
    completed = state.get("completed_ids") or []
    remaining = state.get("remaining_ids") or []
    failed = state.get("failed_ids") or []
    http_403 = state.get("http_403_ids") or []
    total = state.get("total_videos") or (len(completed) + len(remaining))
    total_claims = state.get("total_claims", 0)
    exit_code = state.get("last_exit_code")
    exit_reason = state.get("last_exit_reason") or ""
    backend = state.get("last_backend") or "auto"
    model = state.get("last_model") or ""
    fallback = state.get("fallback") or []
    recheck = state.get("recheck") or {}
    recheck_status = recheck.get("status") or "pending"
    recheck_summary = recheck.get("summary") or ""
    serve_port = state.get("serve_port") or default_serve_port(Path(data_dir))
    updated = state.get("updated_at") or utc_now()

    next_vid = remaining[0] if remaining else "(none)"
    fb_arg = f" --fallback {','.join(fallback)}" if fallback else ""
    resume_cmd = f"python3 -m mindledger resume --data {data_dir}{fb_arg}"
    serve_cmd = (
        "python3 -m mindledger serve"
        if Path(data_dir) == DEFAULT_DATA
        else f"python3 -m mindledger serve --data {data_dir} --port {serve_port}"
    )

    lines = [
        f"# Mindledger Handoff — {data_dir}",
        "",
        f"- **Channel:** {channel}",
        f"- **Source:** `{state.get('source', 'whisper')}`",
        f"- **Progress:** {len(completed)}/{total} videos completed ({total_claims} claims, quotes checked); {len(remaining)} remaining, {len(failed)} failed",
        f"- **Next video:** `{next_vid}`",
        *([f"- **HTTP 403 videos:** `{', '.join(http_403)}`"] if http_403 else []),
        f"- **Last exit:** `{exit_code}` — {exit_reason or 'ok'}",
        f"- **Last backend / model:** `{backend}` / `{model}`" + (f" (fallback: `{','.join(fallback)}`)" if fallback else ""),
        f"- **Recheck:** `{recheck_status}`" + (f" ({recheck_summary})" if recheck_summary else ""),
        f"- **Serve port:** `{serve_port}` (`{serve_cmd}`)",
        f"- **Updated:** `{updated}`",
        "",
        "## Next Action",
        "",
    ]
    if exit_code == 3:
        lines.append("YouTube returned 403/503 on audio download (`exit 3`). Wait several hours before rerunning; do not rotate clients or bypass limits.")
        lines.append("")
    if remaining or exit_code != 0:
        lines += [
            "Resume with one command (existing valid `transcripts/` and `claims/` are reused automatically):",
            "",
            "```bash",
            resume_cmd,
            "```",
        ]
    else:
        lines += [
            "Run complete. Serve the ask box with:",
            "",
            "```bash",
            serve_cmd,
            "```",
        ]
    return "\n".join(lines) + "\n"


def save_state_and_handoff(data_dir: Path, state: dict) -> None:
    state = dict(state)
    state["updated_at"] = utc_now()
    atomic_write(data_dir / "state.json", json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    atomic_write(data_dir / "HANDOFF.md", render_handoff(state))


def reusable_transcript(path: Path, vid: str, source: str) -> dict | None:
    """Reuse an existing valid transcripts/<id>.json when compatible with the requested source."""
    if not path.exists():
        return None
    try:
        t = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(t, dict) or t.get("video_id") != vid:
        return None
    sents = t.get("sentences")
    if not isinstance(sents, list) or not sents:
        return None
    if source == "whisper":
        if t.get("subtitle_kind") != asr.KIND:
            return None
        if "repairs" not in t and asr.find_loops(sents):
            return None
    return t


def reusable_claims(path: Path, t: dict) -> dict | None:
    """Reuse an existing valid claims/<id>.json for the same transcript regardless of backend/model."""
    if not path.exists():
        return None
    try:
        r = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(r, dict):
        return None
    cv = r.get("coverage")
    if (
        r.get("video_id") != t.get("video_id")
        or r.get("subtitle_kind") != t.get("subtitle_kind")
        or not isinstance(r.get("claims"), list)
        or not isinstance(r.get("rejected"), list)
        or not isinstance(cv, dict)
        or cv.get("sentences") != len(t.get("sentences", []))
        or "claim_coverage_pct" not in cv
        or "marked_filler" not in cv
        or "unaccounted" not in cv
        or "title" not in r
        or "upload_date" not in r
    ):
        return None
    return r


def selection_video_ids(data_dir: Path, state: dict | None = None) -> list[str]:
    """Return the ordered video IDs known for a data folder without touching the network."""
    sel_path = data_dir / "selection.json"
    if sel_path.is_file():
        try:
            sel = json.loads(sel_path.read_text())
            if isinstance(sel, list):
                ids = [v["id"] for v in sel if isinstance(v, dict) and v.get("id")]
                if ids:
                    return ids
        except (OSError, json.JSONDecodeError):
            pass
    if state:
        if state.get("mode", "all") == "all":
            cached_ids = [vid for vid in (state.get("channel_video_ids") or []) if isinstance(vid, str) and vid]
            if cached_ids:
                return cached_ids
        seen: set[str] = set()
        ordered: list[str] = []
        for key in ("completed_ids", "remaining_ids"):
            for vid in state.get(key) or []:
                if isinstance(vid, str) and vid and vid not in seen:
                    seen.add(vid)
                    ordered.append(vid)
        if ordered:
            return ordered
    if (data_dir / "claims").is_dir():
        return [p.stem for p in sorted((data_dir / "claims").glob("*.json"))]
    return []


def collect_cached_results(data_dir: Path, video_ids: list[str], source: str = "whisper") -> list[dict]:
    """Read-only scan of valid cached (transcript, claims) pairs on disk in channel order."""
    results: list[dict] = []
    for vid in video_ids:
        t = reusable_transcript(data_dir / "transcripts" / f"{vid}.json", vid, source)
        if t is None:
            continue
        r = reusable_claims(data_dir / "claims" / f"{vid}.json", t)
        if r is not None:
            results.append(r)
    return results


def write_ledger(data_dir: Path, per_video: list[dict]) -> tuple[Path, int]:
    """Atomically write ledger/claims.jsonl from the ordered per-video claim records."""
    ledger = data_dir / "ledger" / "claims.jsonl"
    lines = [
        json.dumps({**c, "title": r["title"], "upload_date": r["upload_date"]}, ensure_ascii=False)
        for r in per_video
        for c in r["claims"]
    ]
    text = ("\n".join(lines) + "\n") if lines else ""
    atomic_write(ledger, text)
    return ledger, len(lines)


def rebuild_state_and_ledger(
    data_dir: Path,
    ids: list[str] | None = None,
    source: str | None = None,
) -> dict:
    """Offline rebuild of ledger/claims.jsonl, state.json, and HANDOFF.md from cached files on disk."""
    prev = load_state(data_dir) or {}
    src = source or prev.get("source") or "whisper"
    video_ids = list(ids) if ids is not None else selection_video_ids(data_dir, prev)
    per_video = collect_cached_results(data_dir, video_ids, src)
    write_ledger(data_dir, per_video)

    done_ids = [r["video_id"] for r in per_video]
    done_set = set(done_ids)
    remaining_ids = [vid for vid in video_ids if vid not in done_set]
    failed_ids = [vid for vid in (prev.get("failed_ids") or []) if vid not in done_set]
    http_403_ids = [vid for vid in (prev.get("http_403_ids") or []) if vid not in done_set]
    total_claims = sum(len(r["claims"]) for r in per_video)

    state = dict(prev)
    state.setdefault("channel", "")
    state["data_dir"] = prev.get("data_dir") or str(data_dir)
    state["source"] = src
    state.setdefault("mode", "all")
    state.setdefault("ids", None)
    state.setdefault("n", 5)
    state.setdefault("workers", 4)
    state.setdefault("effort", "high")
    state.setdefault("last_backend", "auto")
    state.setdefault("last_model", "")
    state.setdefault("fallback", [])
    state.setdefault(
        "recheck",
        {"status": "pending", "exit_code": None, "checked_at": None, "summary": None},
    )
    state["serve_port"] = prev.get("serve_port") or default_serve_port(data_dir)
    if state.get("mode", "all") == "all" and video_ids and not state.get("channel_video_ids"):
        state["channel_video_ids"] = list(video_ids)
    state["completed_ids"] = done_ids
    state["remaining_ids"] = remaining_ids
    state["failed_ids"] = failed_ids
    state["http_403_ids"] = http_403_ids
    state["total_videos"] = len(video_ids)
    state["total_claims"] = total_claims

    exit_code = state.get("last_exit_code")
    exit_reason = state.get("last_exit_reason") or ""
    if exit_code == 3 and exit_reason.startswith("YouTube refused audio download"):
        state["last_exit_reason"] = f"YouTube refused audio download ({len(remaining_ids)} videos remaining)"

    save_state_and_handoff(data_dir, state)
    return state


def _looks_like_data_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    return (
        (d / "state.json").is_file()
        or (d / "selection.json").is_file()
        or (d / "claims").is_dir()
        or (d / "ledger" / "claims.jsonl").is_file()
    )


def discover_data_dirs(root: Path = DEFAULT_DATA) -> list[Path]:
    found: list[Path] = []
    if not root.exists():
        return found
    if _looks_like_data_dir(root):
        found.append(root)
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in _INTERNAL_SUBDIRS or child.name.startswith("."):
            continue
        if _looks_like_data_dir(child):
            found.append(child)
    return found


def inspect_data_dir(data_dir: Path) -> dict:
    """Strictly read-only status summary for a channel data folder."""
    st = load_state(data_dir)
    if st is not None:
        completed = len(st.get("completed_ids") or [])
        total = st.get("total_videos") or (completed + len(st.get("remaining_ids") or []))
        claims_count = st.get("total_claims", 0)
        last_exit_code = st.get("last_exit_code")
        last_exit_reason = st.get("last_exit_reason") or ""
        if (data_dir / "claims").is_dir():
            video_ids = selection_video_ids(data_dir, st)
            disk_results = collect_cached_results(data_dir, video_ids, st.get("source") or "whisper")
            if len(disk_results) > completed:
                completed = len(disk_results)
                total = max(total, len(video_ids))
                claims_count = sum(len(r["claims"]) for r in disk_results)
                if last_exit_code == 3 and last_exit_reason.startswith("YouTube refused audio download"):
                    last_exit_reason = f"YouTube refused audio download ({max(0, total - completed)} videos remaining)"
        recheck = st.get("recheck") or {}
        return {
            "data_dir": str(data_dir),
            "channel": st.get("channel") or "",
            "completed": completed,
            "total": total,
            "claims": claims_count,
            "last_exit_code": last_exit_code,
            "last_exit_reason": last_exit_reason,
            "last_backend": st.get("last_backend") or "",
            "last_model": st.get("last_model") or "",
            "serve_port": st.get("serve_port") or default_serve_port(data_dir),
            "recheck": recheck.get("status") or "pending",
            "has_state": True,
        }

    # Read-only inference for legacy folders without state.json (never writes files)
    claim_files = sorted((data_dir / "claims").glob("*.json")) if (data_dir / "claims").is_dir() else []
    completed = len(claim_files)
    total = completed
    if (data_dir / "selection.json").is_file():
        try:
            sel = json.loads((data_dir / "selection.json").read_text())
            if isinstance(sel, list):
                total = len(sel)
        except (OSError, json.JSONDecodeError):
            pass

    claims_count = 0
    for cp in claim_files:
        try:
            claims_count += len(json.loads(cp.read_text()).get("claims", []))
        except (OSError, json.JSONDecodeError):
            pass

    last_backend, last_model = "", ""
    if (data_dir / "costs.jsonl").is_file():
        try:
            for line in reversed((data_dir / "costs.jsonl").read_text().splitlines()):
                row = json.loads(line)
                if row.get("backend"):
                    last_backend = row.get("backend", "")
                    last_model = row.get("model", "")
                    break
        except (OSError, json.JSONDecodeError):
            pass

    last_exit_code = None
    last_exit_reason = ""
    if (data_dir / "run.log").is_file():
        try:
            lines = [l.strip() for l in (data_dir / "run.log").read_text().splitlines() if l.strip()]
            if lines and lines[-1].startswith("exit "):
                try:
                    last_exit_code = int(lines[-1].split()[1])
                except ValueError:
                    pass
            for line in reversed(lines):
                if line.startswith(("STOPPED", "PAUSED", "done:")):
                    last_exit_reason = line
                    break
        except OSError:
            pass
    elif (data_dir / "map" / "tree.json").is_file() and completed >= total > 0:
        last_exit_code = 0
        last_exit_reason = "completed (map built)"

    return {
        "data_dir": str(data_dir),
        "channel": "",
        "completed": completed,
        "total": total,
        "claims": claims_count,
        "last_exit_code": last_exit_code,
        "last_exit_reason": last_exit_reason,
        "last_backend": last_backend,
        "last_model": last_model,
        "serve_port": default_serve_port(data_dir),
        "recheck": "unknown",
        "has_state": False,
    }


def format_status_table(rows: list[dict]) -> str:
    if not rows:
        return "No Mindledger data folders found."
    out = []
    for r in rows:
        exit_str = f"exit {r['last_exit_code']}" if r["last_exit_code"] is not None else "n/a"
        reason = f" ({r['last_exit_reason']})" if r["last_exit_reason"] else ""
        backend = f"{r['last_backend']}/{r['last_model']}" if r["last_backend"] else "n/a"
        out.append(
            f"{r['data_dir']} | {r['completed']}/{r['total']} videos ({r['claims']} claims) | "
            f"{exit_str}{reason} | backend: {backend} | port: {r['serve_port']} | recheck: {r['recheck']}"
        )
    return "\n".join(out)


def run_recheck(data_dir: Path) -> tuple[int, str]:
    recheck_script = Path(__file__).resolve().parent.parent / "tools" / "recheck.py"
    proc = subprocess.run(
        [sys.executable, str(recheck_script), "--data", str(data_dir)],
        capture_output=True,
        text=True,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode, output
