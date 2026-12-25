"""Download subtitles and metadata with yt-dlp. No AI involved at this step."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

# tools/yt-dlp in this folder, else the one installed together with Mindledger, else any on this computer
YTDLP = ([sys.executable, "tools/yt-dlp"] if Path("tools/yt-dlp").exists()
         else [sys.executable, "-m", "yt_dlp"] if importlib.util.find_spec("yt_dlp") else ["yt-dlp"])
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
VIDEO_LINK = re.compile(r"(?:youtu\.be/|[?&]v=|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])")


def video_id(link: str) -> str | None:
    """The id in a link to one YouTube video, or in a bare id; else None."""
    m = VIDEO_LINK.search(link)
    vid = m.group(1) if m else link.strip()
    return vid if VIDEO_ID.fullmatch(vid) else None


def run_ytdlp(args: list[str], check: bool = False) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(YTDLP + args, capture_output=True, text=True, check=check)
    except FileNotFoundError:
        raise SystemExit("Mindledger needs yt-dlp to read YouTube, and it is not installed. Install it with:\n"
                         "  python3 -m pip install yt-dlp") from None


def list_channel(channel_url: str) -> list[dict]:
    out = run_ytdlp(["--flat-playlist", "--print", "%(id)s|%(duration)s|%(title)s", channel_url.rstrip("/") + "/videos"],
                    check=True).stdout
    vids = []
    for line in out.splitlines():
        vid, dur, title = line.split("|", 2)
        vids.append({"id": vid, "duration": float(dur) if dur not in ("NA", "None") else None, "title": title})
    return vids


def pick_spread(videos: list[dict], n: int) -> list[dict]:
    """Pick n videos evenly from newest to oldest, so a pilot sees the whole time range."""
    if n >= len(videos):
        return videos
    step = (len(videos) - 1) / (n - 1) if n > 1 else 0
    return [videos[round(k * step)] for k in range(n)]


def download_subs(video_ids: list[str], raw_dir: Path, max_refusals: int = 3) -> list[str]:
    """Fetch English subtitles + info.json, one video at a time. Skips videos already on disk.

    YouTube answers HTTP 429 when asked too fast. After a 429 we wait (1, 2, then 4 minutes).
    After `max_refusals` refusals in a row we stop asking: hammering only lengthens the block.
    Returns the ids still missing; the next run fetches only those.
    """
    import time
    raw_dir.mkdir(parents=True, exist_ok=True)
    have = lambda v: bool(list(raw_dir.glob(f"{v}.*.vtt")))
    todo = [v for v in video_ids if not have(v)]
    refusals = 0
    for n, v in enumerate(todo, 1):
        proc = run_ytdlp([
                "--skip-download", "--write-subs", "--write-auto-subs",
                "--sub-langs", "en,en-orig", "--sub-format", "vtt", "--write-info-json",
                "--sleep-requests", "3", "--no-warnings", "-q",
                "-o", str(raw_dir / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={v}",
            ])
        if have(v):
            refusals = 0
            print(f"    [{n}/{len(todo)}] {v}: subtitles saved", flush=True)
            time.sleep(10)
            continue
        if "429" in proc.stderr:
            refusals += 1
            if refusals >= max_refusals:
                print(f"    YouTube refused {refusals} times in a row (HTTP 429). Stopping downloads; "
                      f"try again in an hour or two.", flush=True)
                break
            wait = 60 * 2 ** (refusals - 1)
            print(f"    [{n}/{len(todo)}] {v}: HTTP 429, waiting {wait // 60} min", flush=True)
            time.sleep(wait)
        else:
            print(f"    [{n}/{len(todo)}] {v}: no English subtitles ({proc.stderr.strip()[-120:]})", flush=True)
    return [v for v in video_ids if not have(v)]
