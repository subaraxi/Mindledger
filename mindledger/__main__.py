"""Command line.

  python3 -m mindledger pilot --channel https://www.youtube.com/@SomeChannel --n 5
  python3 -m mindledger pilot --channel ... --all          # every video on the channel
  python3 -m mindledger pilot --channel ... --ids lc6SAUE4uDg,cSdtYm6VJuk   # exactly these videos
  python3 -m mindledger ask "What does he think about psychiatrists?"      # answer with verified quotes
  python3 -m mindledger serve      # the same, as an ask box at http://127.0.0.1:8765

--data DIR (pilot, ask, serve): one folder per channel. Default data/ (the first channel, page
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
from pathlib import Path

from .extract import extract_video
from .fetch import download_subs, list_channel, pick_spread
from .llm import DEFAULT_MODEL, LLM, LLMError, UsageLimit
from .organize import organize
from .render import render
from .transcript import build_transcript
from . import asr

DEFAULT_DATA = Path("data")
CACHE = DEFAULT_DATA / "cache"   # model answers are shared by every channel (keyed by the prompt)


def page_path(d: Path) -> Path:
    """The mind map page. The first channel keeps out/mindmap.html; any other data folder gets its own."""
    return Path("out/mindmap.html") if d == DEFAULT_DATA else d / "mindmap.html"


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1))


def _whisper_transcript(D: Path, vid: str, n: int, total: int, holder: dict):
    """Audio -> data/transcripts/<id>.json. Returns the transcript, or None if YouTube refused
    the audio. The Whisper worker is started on first use and kept in holder["w"]."""
    out = D / "transcripts" / f"{vid}.json"
    if out.exists():
        t = json.loads(out.read_text())
        # Reuse it unless it still holds a repetition loop (transcripts made before the loop check).
        if t.get("subtitle_kind") == asr.KIND and ("repairs" in t or not asr.find_loops(t["sentences"])):
            return t
        print(f"    [{n}/{total}] {vid}: transcript has a repetition loop; transcribing again", flush=True)
    try:
        audio = asr.download_audio(vid, D / "audio", D / "raw")
    except asr.DownloadError as e:
        print(f"    [{n}/{total}] {e}", flush=True)
        return None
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


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["ask"]:
        from .ask import main as ask_main
        return ask_main(argv[1:])
    if argv[:1] == ["serve"]:
        from .serve import main as serve_main
        return serve_main(argv[1:])
    ap = argparse.ArgumentParser(prog="mindledger")
    ap.add_argument("command", choices=["pilot"])
    ap.add_argument("--channel", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--n", type=int, default=5, help="videos to process, spread newest to oldest")
    g.add_argument("--all", action="store_true")
    g.add_argument("--ids", help="comma-separated video ids, processed in this order")
    ap.add_argument("--source", choices=["whisper", "captions"], default="whisper")
    ap.add_argument("--backend", choices=["claude-cli", "anthropic"], default="claude-cli")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="this channel's folder (default data/, the first channel); the page goes in it as mindmap.html")
    a = ap.parse_args(argv)
    D = a.data

    print("1/5 listing channel ...", flush=True)
    videos = list_channel(a.channel)
    if a.ids:
        by_id = {v["id"]: v for v in videos}
        chosen = [by_id.get(i, {"id": i, "duration": None, "title": i}) for i in a.ids.split(",")]
    else:
        chosen = videos if a.all else pick_spread(videos, a.n)
    _write(D / "selection.json", chosen)
    print(f"    {len(videos)} videos on channel, processing {len(chosen)}", flush=True)

    if a.source == "captions":
        print("2/5 downloading subtitles (yt-dlp) ...", flush=True)
        missing = download_subs([v["id"] for v in chosen], D / "raw")
        if missing:
            print(f"    WARNING: no subtitles yet for {missing} (rate limit?). Rerun later; finished work is kept.", flush=True)
        ids = [v["id"] for v in chosen if v["id"] not in missing]
    else:
        print(f"2/5 audio is downloaded and transcribed one video at a time (Whisper {asr.MODEL}, GPU) ...", flush=True)
        missing, ids = [], [v["id"] for v in chosen]
        whisper: dict = {}

    llm = LLM(a.backend, a.model, CACHE, D / "costs.jsonl", a.effort)
    per_video = []
    print("3/5 transcripts + claim extraction + verification ...", flush=True)
    failed = []
    for n, vid in enumerate(ids, 1):
        if a.source == "captions":
            t = build_transcript(D / "raw", vid)
            _write(D / "transcripts" / f"{vid}.json", t)
        else:
            try:
                t = _whisper_transcript(D, vid, n, len(ids), whisper)
            except asr.WorkerStartError as e:
                print(f"\nSTOPPED: Whisper cannot start: {e}", flush=True)
                return 4
            except RuntimeError as e:
                print(f"    {vid}: Whisper FAILED ({e}); skipped, rerun to retry", flush=True)
                failed.append(vid)
                continue
            if t is None:  # audio refused: stop downloading, keep finished work
                missing = ids[n - 1:]
                print(f"    stopping downloads; {len(missing)} videos left for the next run", flush=True)
                break
        try:
            r = extract_video(llm, t, workers=a.workers)
        except UsageLimit as e:
            print(f"\nSTOPPED at video {n}/{len(ids)}: Claude usage limit ({e}).\n"
                  f"Finished work is cached. Run the same command again after the reset to continue.", flush=True)
            return 2
        except LLMError as e:
            print(f"    {vid}: FAILED ({e}); skipped, rerun to retry", flush=True)
            failed.append(vid)
            continue
        r["duration"], r["subtitle_kind"] = t["duration"], t["subtitle_kind"]
        _write(D / "claims" / f"{vid}.json", r)
        cv = r["coverage"]
        print(f"    [{n}/{len(ids)}] {vid}: {len(r['claims'])} claims, covered {cv['claim_coverage_pct']}%, "
              f"filler {cv['marked_filler']}, unaccounted {cv['unaccounted']}, rejected {len(r['rejected'])}", flush=True)
        per_video.append(r)
    if failed:
        print(f"    WARNING: {len(failed)} videos failed: {failed}", flush=True)
    if a.source == "whisper" and "w" in whisper:
        whisper["w"].close()

    claims = [c for r in per_video for c in r["claims"]]
    ledger = D / "ledger" / "claims.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("w") as f:
        for r in per_video:
            for c in r["claims"]:
                f.write(json.dumps({**c, "title": r["title"], "upload_date": r["upload_date"]}, ensure_ascii=False) + "\n")
    print(f"    ledger: {len(claims)} claims -> {ledger}", flush=True)

    if missing and a.all:
        print(f"\nPAUSED before the map: {len(missing)} videos still have no transcript (YouTube refused a download).\n"
              f"Extracted videos are saved. Run the same command again later; the map is built once all are in.", flush=True)
        return 3

    print("4/5 organizing into a mind map ...", flush=True)
    try:
        tree = organize(llm, claims, workers=a.workers)
    except UsageLimit as e:
        print(f"\nSTOPPED while organizing: Claude usage limit ({e}). Rerun the same command after the reset.", flush=True)
        return 2
    _write(D / "map" / "tree.json", tree)
    print(f"    {len(tree['themes'])} themes, unplaced {tree['unplaced']}", flush=True)

    out = page_path(D)
    print(f"5/5 rendering {out} ...", flush=True)
    costs = [json.loads(l) for l in (D / "costs.jsonl").read_text().splitlines()] if (D / "costs.jsonl").exists() else []
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(tree, claims, per_video, costs, a.channel.rstrip("/").split("/")[-1]))
    print(f"    done: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
