"""Mindledger: did they really say it?

Quick start (no AI, no graphics card):
  mindledger add https://www.youtube.com/watch?v=...       # save a video's captions
  mindledger check "the exact words"                       # said word for word? where?
  mindledger mcp                                           # the same for AI apps (Claude Code, Codex)

A whole channel, with claims and a mind map (from a downloaded copy of the project):
  python3 -m mindledger pilot --channel https://www.youtube.com/@SomeChannel --n 5
  python3 -m mindledger pilot --channel ... --all          # every video on the channel
  python3 -m mindledger pilot --channel ... --ids lc6SAUE4uDg,cSdtYm6VJuk   # exactly these videos
  python3 -m mindledger status                             # show progress/exit/port/recheck for all data folders
  python3 -m mindledger resume --data data/<channel>       # resume from state.json and run tools/recheck.py on exit 0
  python3 -m mindledger ask "What does he think about psychiatrists?"      # answer with checked quotes
  python3 -m mindledger serve      # the same, as an ask box at http://127.0.0.1:8765

--data DIR (pilot, resume, ask, serve, mcp, check): one folder per channel. Default data/ (the first channel, page
out/mindmap.html). Another channel: --data data/<name>, page data/<name>/mindmap.html.

--source whisper (default): download each video's audio and transcribe it on the GPU
(mindledger/asr.py), then extract it at once. --source captions: YouTube subtitles.

Every step reads and writes files under data/, so any step can be rerun alone and
finished work (and cached model answers) are reused.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import asr
from .extract import extract_video
from .fetch import download_subs, list_channel, pick_spread
from .handoff import (
    DEFAULT_DATA,
    collect_cached_results,
    default_serve_port,
    discover_data_dirs,
    format_status_table,
    inspect_data_dir,
    load_state,
    rebuild_state_and_ledger,
    reusable_claims,
    reusable_transcript,
    run_recheck,
    save_state_and_handoff,
    utc_now,
    write_ledger,
)
from .llm import BACKENDS, LLM, LLMError, UsageLimit, default_model_for, parse_fallback
from .organize import organize
from .meaning import all_warnings
from .render import render
from .transcript import build_transcript

CACHE = DEFAULT_DATA / "cache"   # model answers are shared by every channel (keyed by the prompt)
MAX_CONSECUTIVE_403 = 3
HTTP_403_PAUSE = 10.0


def page_path(d: Path) -> Path:
    """The mind map page. The first channel keeps out/mindmap.html; any other data folder gets its own."""
    return Path("out/mindmap.html") if d == DEFAULT_DATA else d / "mindmap.html"


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1))


_reusable_transcript = reusable_transcript
_reusable_claims = reusable_claims


def _whisper_transcript(D: Path, vid: str, n: int, total: int, holder: dict):
    """Audio -> data/transcripts/<id>.json. Returns the transcript, or None if YouTube refused
    the audio. The Whisper worker is started on first use and kept in holder["w"]."""
    holder["last_download"] = None
    holder["last_download_error"] = None
    out = D / "transcripts" / f"{vid}.json"
    if out.exists():
        t = json.loads(out.read_text())
        # Reuse it unless it still holds a repetition loop (transcripts made before the loop check).
        if t.get("subtitle_kind") == asr.KIND and ("repairs" in t or not asr.find_loops(t["sentences"])):
            holder["last_download"] = "cached"
            return t
        print(f"    [{n}/{total}] {vid}: transcript has a repetition loop; transcribing again", flush=True)
    cookies = holder.get("cookies")
    dl_kwargs = {"cookies": cookies} if cookies else {}
    try:
        audio = asr.download_audio(vid, D / "audio", D / "raw", **dl_kwargs)
    except asr.DownloadError as e:
        holder["last_download"] = "http_403" if e.is_http_403 else "error"
        holder["last_download_error"] = str(e)
        print(f"    [{n}/{total}] {e}", flush=True)
        return None
    holder["last_download"] = "ok"
    if "w" not in holder:
        holder["w"] = asr.Whisper()
        print(f"    Whisper worker ready: {holder['w'].device}", flush=True)
    worker = holder["w"]
    info_path = D / "raw" / f"{vid}.info.json"
    full = json.loads(info_path.read_text()) if info_path.exists() else {}
    info = {k: full.get(k) for k in ("title", "upload_date", "duration")}
    r = worker.transcribe(vid, audio, info, out)
    print(f"    [{n}/{total}] {vid}: transcribed {r['audio_seconds']:.0f}s of audio in {r['seconds']:.0f}s, "
          f"{r['sentences']} sentences", flush=True)
    return json.loads(out.read_text())


def _load_cached_channel_videos(D: Path, prev_state: dict, channel: str, mode_all: bool) -> list[dict] | None:
    """Return cached ordered channel video entries if available for this channel without calling YouTube."""
    if prev_state.get("channel") and prev_state.get("channel") != channel:
        return None
    sel_by_id: dict[str, dict] = {}
    sel_list: list[dict] = []
    sel_path = D / "selection.json"
    if sel_path.is_file():
        try:
            raw_sel = json.loads(sel_path.read_text())
            if isinstance(raw_sel, list):
                sel_list = [v for v in raw_sel if isinstance(v, dict) and v.get("id")]
                sel_by_id = {v["id"]: v for v in sel_list}
        except (OSError, json.JSONDecodeError):
            pass
    cached_ids = [vid for vid in (prev_state.get("channel_video_ids") or []) if isinstance(vid, str) and vid]
    if cached_ids:
        return [sel_by_id.get(vid, {"id": vid, "duration": None, "title": vid}) for vid in cached_ids]
    if mode_all and sel_list:
        return sel_list
    return None


def _status_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mindledger status")
    ap.add_argument("--root", type=Path, default=DEFAULT_DATA, help="parent directory to scan (default data/)")
    ap.add_argument("--data", type=Path, default=None, help="inspect one specific data folder")
    ap.add_argument("--json", action="store_true", dest="as_json", help="print machine-readable JSON")
    a = ap.parse_args(argv)
    dirs = [a.data] if a.data is not None else discover_data_dirs(a.root)
    rows = [inspect_data_dir(d) for d in dirs]
    if a.as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(format_status_table(rows))
    return 0


def _rebuild_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mindledger rebuild")
    ap.add_argument("--data", type=Path, required=True, help="channel data folder to rebuild offline from disk")
    ap.add_argument("--source", choices=["whisper", "captions"], default=None)
    a = ap.parse_args(argv)
    st = rebuild_state_and_ledger(a.data, source=a.source)
    print(
        f"{a.data}: rebuilt {len(st['completed_ids'])}/{st['total_videos']} videos "
        f"({st['total_claims']} claims, {len(st['remaining_ids'])} remaining)",
        flush=True,
    )
    return 0


def _resume_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mindledger resume")
    ap.add_argument("--data", type=Path, required=True, help="channel data folder containing state.json")
    ap.add_argument("--backend", choices=list(BACKENDS), default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback", default=None, help="comma-separated fallback CLI list (e.g. agy-cli,codex-cli,claude-cli)")
    ap.add_argument("--cli-cmd", default=None, help="command template for custom-cli")
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--cookies", default=None, help="Netscape cookies.txt for yt-dlp (or set MINDLEDGER_YT_COOKIES)")
    ap.add_argument("--refresh-channel", action="store_true",
                    help="re-query YouTube for the channel video list instead of reusing cached state.json IDs")
    a = ap.parse_args(argv)

    st = load_state(a.data)
    if st is None or not st.get("channel"):
        print(f"ERROR: {a.data / 'state.json'} not found or incomplete. Run `python3 -m mindledger status` or start with `pilot`.", flush=True)
        return 1

    prev_backend = st.get("last_backend") or "auto"
    backend = a.backend or prev_backend
    if a.model is not None:
        model = a.model
    elif backend == prev_backend and st.get("last_model"):
        model = st["last_model"]
    else:
        model = None  # let new backend pick its own default model

    fallback = a.fallback if a.fallback is not None else ",".join(st.get("fallback") or [])
    pilot_argv = [
        "pilot",
        "--channel", st["channel"],
        "--source", st.get("source", "whisper"),
        "--data", str(a.data),
        "--backend", backend,
        "--effort", a.effort or st.get("effort", "high"),
        "--workers", str(a.workers if a.workers is not None else st.get("workers", 4)),
    ]
    mode = st.get("mode", "all")
    if mode == "ids" and st.get("ids"):
        pilot_argv += ["--ids", st["ids"]]
    elif mode == "n" and st.get("n"):
        pilot_argv += ["--n", str(st["n"])]
    else:
        pilot_argv.append("--all")

    if model:
        pilot_argv += ["--model", model]
    if fallback:
        pilot_argv += ["--fallback", fallback]
    if a.cli_cmd:
        pilot_argv += ["--cli-cmd", a.cli_cmd]
    if a.cookies:
        pilot_argv += ["--cookies", a.cookies]
    if a.refresh_channel:
        pilot_argv.append("--refresh-channel")
    else:
        pilot_argv.append("--use-cached-channel")

    rc = main(pilot_argv)
    if rc != 0:
        return rc

    print(f"Running recheck on {a.data} ...", flush=True)
    recheck_rc, recheck_out = run_recheck(a.data)
    if recheck_out:
        print(recheck_out, flush=True)

    updated = load_state(a.data) or dict(st)
    updated["recheck"] = {
        "status": "passed" if recheck_rc == 0 else "failed",
        "exit_code": recheck_rc,
        "checked_at": utc_now(),
        "summary": " | ".join(recheck_out.splitlines()[-2:]) if recheck_out else "",
    }
    save_state_and_handoff(a.data, updated)
    return 0 if recheck_rc == 0 else recheck_rc


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0
    if argv[0] == "add":
        from .add import main as add_main
        return add_main(argv[1:])
    if argv[0] == "check":
        from .add import check_main
        return check_main(argv[1:])
    if argv[:1] == ["ask"]:
        from .ask import main as ask_main
        return ask_main(argv[1:])
    if argv[:1] == ["serve"]:
        from .serve import main as serve_main
        return serve_main(argv[1:])
    if argv[:1] == ["mcp"]:
        from .mcp import main as mcp_main
        return mcp_main(argv[1:])
    if argv[:1] == ["status"]:
        return _status_main(argv[1:])
    if argv[:1] == ["rebuild"]:
        return _rebuild_main(argv[1:])
    if argv[:1] == ["resume"]:
        return _resume_main(argv[1:])

    ap = argparse.ArgumentParser(prog="mindledger")
    ap.add_argument("command", choices=["pilot"])
    ap.add_argument("--channel", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--n", type=int, default=5, help="videos to process, spread newest to oldest")
    g.add_argument("--all", action="store_true")
    g.add_argument("--ids", help="comma-separated video ids, processed in this order")
    ap.add_argument("--source", choices=["whisper", "captions"], default="whisper")
    ap.add_argument("--backend", choices=list(BACKENDS), default="claude-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback", default=None, help="comma-separated fallback CLI list (e.g. agy-cli,codex-cli,claude-cli)")
    ap.add_argument("--cli-cmd", default=None, help="command template for custom-cli")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cookies", default=None, help="Netscape cookies.txt for yt-dlp (or set MINDLEDGER_YT_COOKIES)")
    ap.add_argument("--refresh-channel", action="store_true",
                    help="re-query YouTube for the channel video list instead of reusing cached state.json IDs")
    ap.add_argument("--use-cached-channel", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="this channel's folder (default data/, the first channel); the page goes in it as mindmap.html")
    a = ap.parse_args(argv)
    D = a.data
    fb_raw = a.fallback
    fb_list = parse_fallback(fb_raw)

    prev_state = load_state(D) or {}
    serve_port = prev_state.get("serve_port") or default_serve_port(D)
    recheck_state = prev_state.get("recheck") or {
        "status": "pending",
        "exit_code": None,
        "checked_at": None,
        "summary": None,
    }
    mode = "ids" if a.ids else ("all" if a.all else "n")

    resolved_model = a.model or (None if a.backend == "auto" else default_model_for(a.backend))
    llm_kwargs = {}
    if fb_raw:
        llm_kwargs["fallback"] = fb_raw
    if a.cli_cmd:
        llm_kwargs["cli_cmd"] = a.cli_cmd
    llm = LLM(a.backend, resolved_model, CACHE, D / "costs.jsonl", a.effort, **llm_kwargs)

    active_backend = getattr(llm, "backend", a.backend)
    active_model = getattr(llm, "model", resolved_model or default_model_for(a.backend))

    state: dict = {
        "channel": a.channel,
        "data_dir": str(D),
        "source": a.source,
        "mode": mode,
        "ids": a.ids,
        "n": a.n,
        "workers": a.workers,
        "effort": a.effort,
        "last_backend": active_backend,
        "last_model": active_model,
        "fallback": fb_list,
        "channel_video_ids": list(prev_state.get("channel_video_ids") or []),
        "channel_videos_cached_at": prev_state.get("channel_videos_cached_at"),
        "completed_ids": [],
        "remaining_ids": [],
        "failed_ids": [],
        "http_403_ids": [],
        "total_videos": 0,
        "total_claims": 0,
        "last_exit_code": None,
        "last_exit_reason": "running",
        "recheck": recheck_state,
        "serve_port": serve_port,
    }

    ids: list[str] = []
    per_video: list[dict] = []
    results_by_id: dict[str, dict] = {}
    failed: list[str] = []
    http_403_ids: list[str] = []
    whisper: dict = {"cookies": a.cookies} if a.cookies else {}
    ledger_written = False
    exit_code = 1
    exit_reason = "interrupted"

    def _ordered_results() -> list[dict]:
        return [results_by_id[v] for v in ids if v in results_by_id]

    def _sync_state(code: int | None = None, reason: str | None = None) -> None:
        if ids:
            ordered = _ordered_results()
            done_ids = [r["video_id"] for r in ordered]
            done_set = set(done_ids)
            state["completed_ids"] = done_ids
            state["remaining_ids"] = [v for v in ids if v not in done_set]
            state["failed_ids"] = list(failed)
            state["http_403_ids"] = [v for v in http_403_ids if v not in done_set]
            state["total_videos"] = len(ids)
            state["total_claims"] = sum(len(r["claims"]) for r in ordered)
        elif prev_state:
            state["completed_ids"] = list(prev_state.get("completed_ids") or [])
            state["remaining_ids"] = list(prev_state.get("remaining_ids") or [])
            state["failed_ids"] = list(prev_state.get("failed_ids") or [])
            state["http_403_ids"] = list(prev_state.get("http_403_ids") or [])
            state["total_videos"] = prev_state.get("total_videos", 0)
            state["total_claims"] = prev_state.get("total_claims", 0)
        state["last_backend"] = getattr(llm, "backend", state["last_backend"])
        state["last_model"] = getattr(llm, "model", state["last_model"])
        if code is not None:
            state["last_exit_code"] = code
        if reason is not None:
            state["last_exit_reason"] = reason
        save_state_and_handoff(D, state)

    try:
        cached_videos = (
            _load_cached_channel_videos(D, prev_state, a.channel, a.all)
            if (a.use_cached_channel and not a.refresh_channel)
            else None
        )
        if cached_videos is not None:
            videos = cached_videos
            state["channel_video_ids"] = [v["id"] for v in videos]
            print(
                f"1/5 reusing cached channel list ({len(videos)} videos; pass --refresh-channel to refresh) ...",
                flush=True,
            )
        else:
            print("1/5 listing channel ...", flush=True)
            videos = list_channel(a.channel)
            state["channel_video_ids"] = [v["id"] for v in videos]
            state["channel_videos_cached_at"] = utc_now()
        if a.ids:
            by_id = {v["id"]: v for v in videos}
            chosen = [by_id.get(i, {"id": i, "duration": None, "title": i}) for i in a.ids.split(",")]
        else:
            chosen = videos if a.all else pick_spread(videos, a.n)
        _write(D / "selection.json", chosen)
        print(f"    {len(videos)} videos on channel, processing {len(chosen)}", flush=True)

        if a.source == "captions":
            print("2/5 downloading subtitles (yt-dlp) ...", flush=True)
            need_dl = [
                v["id"] for v in chosen
                if _reusable_transcript(D / "transcripts" / f"{v['id']}.json", v["id"], "captions") is None
            ]
            missing = download_subs(need_dl, D / "raw") if need_dl else []
            if missing:
                print(f"    WARNING: no subtitles yet for {missing} (rate limit?). Rerun later; finished work is kept.", flush=True)
            ids = [v["id"] for v in chosen if v["id"] not in missing]
        else:
            print(f"2/5 audio is downloaded and transcribed one video at a time (Whisper {asr.MODEL}, GPU) ...", flush=True)
            missing, ids = [], [v["id"] for v in chosen]

        results_by_id = {r["video_id"]: r for r in collect_cached_results(D, ids, a.source)}
        _sync_state(None, "extracting")

        downloads_blocked = False
        consecutive_403 = 0
        print("3/5 transcripts + claim extraction + quote check ...", flush=True)
        for n, vid in enumerate(ids, 1):
            if a.source == "captions":
                t = _reusable_transcript(D / "transcripts" / f"{vid}.json", vid, "captions")
                if t is None:
                    t = build_transcript(D / "raw", vid)
                    _write(D / "transcripts" / f"{vid}.json", t)
            else:
                if downloads_blocked:
                    t = _reusable_transcript(D / "transcripts" / f"{vid}.json", vid, "whisper")
                    if t is None:
                        missing.append(vid)
                        continue
                else:
                    try:
                        t = _whisper_transcript(D, vid, n, len(ids), whisper)
                    except asr.WorkerStartError as e:
                        print(f"\nSTOPPED: Whisper cannot start: {e}", flush=True)
                        exit_code, exit_reason = 4, f"Whisper cannot start: {e}"
                        return 4
                    except RuntimeError as e:
                        print(f"    {vid}: Whisper FAILED ({e}); skipped, rerun to retry", flush=True)
                        results_by_id.pop(vid, None)
                        failed.append(vid)
                        _sync_state(None, f"whisper failed on {vid}")
                        continue
                    if t is None:
                        dl_status = whisper.get("last_download")
                        missing.append(vid)
                        if dl_status == "error":
                            failed.append(vid)
                            _sync_state(None, f"download failed on {vid}")
                            continue
                        if vid not in http_403_ids:
                            http_403_ids.append(vid)
                        consecutive_403 += 1
                        _sync_state(None, f"HTTP 403 on {vid} ({consecutive_403}/{MAX_CONSECUTIVE_403})")
                        if consecutive_403 >= MAX_CONSECUTIVE_403:
                            downloads_blocked = True
                            print(
                                f"    {consecutive_403} consecutive HTTP 403 failures; stopping new audio downloads "
                                "and scanning remaining videos to preserve cached transcripts and claims",
                                flush=True,
                            )
                        else:
                            print(
                                f"    [{n}/{len(ids)}] {vid}: isolated HTTP 403 ({consecutive_403}/{MAX_CONSECUTIVE_403}); "
                                "recorded in state.json and continuing",
                                flush=True,
                            )
                            if n < len(ids) and HTTP_403_PAUSE > 0:
                                time.sleep(HTTP_403_PAUSE)
                        continue
                    if whisper.get("last_download") == "ok":
                        consecutive_403 = 0

            claim_file = D / "claims" / f"{vid}.json"
            reused = _reusable_claims(claim_file, t)
            if reused is not None:
                cv = reused["coverage"]
                print(f"    [{n}/{len(ids)}] {vid}: reused {len(reused['claims'])} claims, covered {cv['claim_coverage_pct']}%, "
                      f"filler {cv['marked_filler']}, unaccounted {cv['unaccounted']}, rejected {len(reused['rejected'])}", flush=True)
                results_by_id[vid] = reused
                per_video.append(reused)
                _sync_state(None, f"reused {vid}")
                continue

            if downloads_blocked:
                missing.append(vid)
                continue

            try:
                r = extract_video(llm, t, workers=a.workers)
            except UsageLimit as e:
                cur_backend = getattr(llm, "backend", a.backend)
                print(f"\nSTOPPED at video {n}/{len(ids)}: {cur_backend} usage limit ({e}).\n"
                      f"Finished work is cached. Run the same command again after the reset to continue.", flush=True)
                exit_code, exit_reason = 2, f"{cur_backend} usage limit ({e})"
                return 2
            except LLMError as e:
                print(f"    {vid}: FAILED ({e}); skipped, rerun to retry", flush=True)
                results_by_id.pop(vid, None)
                failed.append(vid)
                _sync_state(None, f"extraction failed on {vid}: {e}")
                continue

            r["duration"], r["subtitle_kind"] = t["duration"], t["subtitle_kind"]
            r["provenance"] = {
                "backend": getattr(llm, "backend", a.backend),
                "model": getattr(llm, "model", state["last_model"]),
                "at": utc_now(),
            }
            _write(claim_file, r)
            state["recheck"] = {"status": "pending", "exit_code": None, "checked_at": None, "summary": None}
            cv = r["coverage"]
            print(f"    [{n}/{len(ids)}] {vid}: {len(r['claims'])} claims, covered {cv['claim_coverage_pct']}%, "
                  f"filler {cv['marked_filler']}, unaccounted {cv['unaccounted']}, rejected {len(r['rejected'])}", flush=True)
            results_by_id[vid] = r
            per_video.append(r)
            _sync_state(None, f"extracted {vid}")

        if failed:
            print(f"    WARNING: {len(failed)} videos failed: {failed}", flush=True)

        per_video = _ordered_results()
        claims = [c for r in per_video for c in r["claims"]]
        ledger, n_claims = write_ledger(D, per_video)
        ledger_written = True
        print(f"    ledger: {n_claims} claims -> {ledger}", flush=True)

        if missing and a.all:
            print(f"\nPAUSED before the map: {len(missing)} videos still have no transcript (YouTube refused a download).\n"
                  f"Extracted videos are saved. Run the same command again later; the map is built once all are in.", flush=True)
            exit_code, exit_reason = 3, f"YouTube refused audio download ({len(missing)} videos remaining)"
            return 3

        print("4/5 organizing into a mind map ...", flush=True)
        try:
            tree = organize(llm, claims, workers=a.workers)
        except UsageLimit as e:
            cur_backend = getattr(llm, "backend", a.backend)
            print(f"\nSTOPPED while organizing: {cur_backend} usage limit ({e}). Rerun the same command after the reset.", flush=True)
            exit_code, exit_reason = 2, f"{cur_backend} usage limit while organizing ({e})"
            return 2
        _write(D / "map" / "tree.json", tree)
        print(f"    {len(tree['themes'])} themes, unplaced {tree['unplaced']}", flush=True)

        out = page_path(D)
        print(f"5/5 rendering {out} ...", flush=True)
        costs = [json.loads(l) for l in (D / "costs.jsonl").read_text().splitlines()] if (D / "costs.jsonl").exists() else []
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(tree, claims, per_video, costs, a.channel.rstrip("/").split("/")[-1],
                              all_warnings(claims, D)))
        print(f"    done: {out}", flush=True)
        exit_code, exit_reason = 0, f"completed ({len(per_video)} videos, {len(claims)} claims)"
        return 0
    except KeyboardInterrupt:
        print("\nSTOPPED: interrupted (SIGINT). Progress saved to state.json and HANDOFF.md.", flush=True)
        exit_code, exit_reason = 130, "interrupted (SIGINT)"
        return 130
    finally:
        if a.source == "whisper" and "w" in whisper:
            whisper["w"].close()
        if ids and not ledger_written:
            write_ledger(D, _ordered_results())
        _sync_state(exit_code, exit_reason)


if __name__ == "__main__":
    sys.exit(main())
