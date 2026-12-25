"""The quick start: one video, its captions, no AI and no graphics card.

  mindledger add https://www.youtube.com/watch?v=...      # save the captions of a video
  mindledger check "the exact words"                      # were they said, word for word?

add    YouTube link -> yt-dlp (captions only) -> <folder>/raw/<id>.<lang>.vtt -> <folder>/transcripts/<id>.json
check  the same check_quote the AI apps get from `mindledger mcp`

The folder is ~/Mindledger/my-videos unless --data says otherwise. A transcript that is already there
is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from . import fetch
from .ask import D
from .handoff import atomic_write
from .transcript import build_transcript


class AddError(Exception):
    """Something the person can read and act on."""


class Refused(AddError):
    """YouTube said: too many requests, or forbidden. Asking again soon makes it worse."""


def home_folder() -> Path:
    return Path.home() / "Mindledger" / "my-videos"


def default_folder() -> Path:
    """Where `check` and `mcp` look without --data: data/ if a channel is there, else what `add` saved."""
    return D if (D / "transcripts").is_dir() or not home_folder().is_dir() else home_folder()


def _ytdlp(args: list[str]) -> str:
    p = fetch.run_ytdlp(args)
    if p.returncode:
        if "HTTP Error 429" in p.stderr or "HTTP Error 403" in p.stderr:
            raise Refused("YouTube refused (too many requests). Wait a few hours, then run the same command again.")
        errors = [x for x in p.stderr.splitlines() if x.startswith("ERROR")]
        raise AddError(f"YouTube could not be read: {(errors or p.stderr.strip().splitlines() or ['no reason given'])[-1]}")
    return p.stdout


def pick_captions(info: dict, lang: str | None) -> tuple[str, str]:
    """(code, "manual" or "automatic") of captions in the language that is SPOKEN.
    YouTube also lists machine translations; those are not the speaker's words."""
    manual = [k for k in info.get("subtitles") or {} if k != "live_chat"]
    auto = list(info.get("automatic_captions") or {})
    spoken = lang or info.get("language")
    if not manual and not auto:
        raise AddError("this video has no captions. Mindledger can also listen to the audio itself, but that needs "
                       "an NVIDIA graphics card: see \"A whole channel\" in README.md.")
    if not spoken:
        originals = {k.removesuffix("-orig") for k in auto if k.endswith("-orig")}
        if len(originals) != 1:
            raise AddError("YouTube does not say which language is spoken in this video. It has captions in: "
                           f"{', '.join(manual or auto)}. Run it again with the spoken one, for example: --lang {(manual or auto)[0]}")
        spoken = originals.pop()
    base = spoken.split("-")[0]
    same = sorted((k for k in manual if k.split("-")[0] == base), key=lambda k: (k != spoken, len(k), k))
    if same:
        return same[0], "manual"
    known = (info.get("language") or base).split("-")[0]
    codes = [f"{spoken}-orig", f"{base}-orig"]
    if known == base and not any(k.endswith("-orig") for k in auto):
        codes += [spoken, base]  # YouTube marked no originals, so the spoken language's own code is the original
    for k in codes:
        if k in auto:
            return k, "automatic"
    raise AddError(f"this video has no captions in the spoken language ({spoken}), only in: {', '.join((manual or auto)[:8])}. "
                   "Those are a translation, not the speaker's own words, so they are not used.")


def add_video(link: str, d: Path, lang: str | None) -> tuple[dict, bool]:
    """(transcript, is it new?)"""
    vid = fetch.video_id(link)
    if vid is None:
        raise AddError(f"{link!r} is not a link to one video. It should look like https://www.youtube.com/watch?v=...")
    out = d / "transcripts" / f"{vid}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8")), False
    print(f"1/2 asking YouTube which captions {vid} has ...", flush=True)
    text = _ytdlp(["-J", "--skip-download", "--no-warnings", f"https://www.youtube.com/watch?v={vid}"])
    info = json.loads(text)
    code, kind = pick_captions(info, lang)
    print(f"2/2 downloading the captions ({code}, made by {'a person' if kind == 'manual' else 'a computer'}) ...", flush=True)
    raw = d / "raw"
    atomic_write(raw / f"{vid}.info.json", text)
    _ytdlp(["--load-info-json", str(raw / f"{vid}.info.json"), "--skip-download", "--no-warnings", "-q",
            "--write-subs" if kind == "manual" else "--write-auto-subs", "--sub-langs", code, "--sub-format", "vtt",
            "-o", str(raw / "%(id)s.%(ext)s")])
    if not (raw / f"{vid}.{code}.vtt").exists():
        raise AddError("YouTube listed captions but sent none. Try again later.")
    t = build_transcript(raw, vid, raw / f"{vid}.{code}.vtt")
    if not t["sentences"]:
        raise AddError("the captions are empty.")
    t["subtitle_kind"], t["language"] = kind, code.removesuffix("-orig")
    atomic_write(out, json.dumps(t, ensure_ascii=False, indent=1))
    return t, True


def connect_lines(d: Path) -> list[str]:
    """The exact commands that give this folder to an AI app."""
    on_path = shutil.which("mindledger")
    server = ([on_path] if on_path else [sys.executable, "-m", "mindledger"]) + ["mcp", "--data", str(d.absolute())]
    # run from a downloaded copy instead of an installed one: the AI app must be told where the code is
    root = Path(__file__).resolve().parent.parent
    env = [] if on_path or (root.name in ("site-packages", "dist-packages")) else [f"PYTHONPATH={root}"]
    return ["  " + shlex.join(["claude", "mcp", "add", "mindledger", "-s", "user", *(x for e in env for x in ("-e", e)), "--", *server]),
            "  " + shlex.join(["codex", "mcp", "add", "mindledger", *(x for e in env for x in ("--env", e)), "--", *server])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mindledger add", description="Save the captions of YouTube videos. No AI, no graphics card.")
    ap.add_argument("links", nargs="+", metavar="link", help="a link to one video (several are allowed)")
    ap.add_argument("--data", type=Path, default=None, help="folder to save in (default ~/Mindledger/my-videos)")
    ap.add_argument("--lang", default=None, help="the language spoken in the video, if YouTube does not say (for example en)")
    a = ap.parse_args(argv)
    d = a.data or home_folder()
    done, failed = [], 0
    for link in a.links:
        try:
            t, new = add_video(link, d, a.lang)
        except Refused as e:
            print(f"STOPPED: {e}")
            return 3
        except AddError as e:
            print(f"NOT ADDED {link}: {e}")
            failed += 1
            continue
        done.append(t)
        print(f"{'ADDED' if new else 'already there'}: \"{t['title']}\", {len(t['sentences'])} sentences -> "
              f"{d / 'transcripts' / (t['video_id'] + '.json')}")
    if done:
        words = max(done[-1]["sentences"], key=lambda s: min(len(s["text"].split()), 12))["text"].split()[:8]
        where = [] if d == default_folder() else ["--data", str(d)]
        print("\nTry it:\n  " + shlex.join(["mindledger", "check", " ".join(words), *where])
              + "\n\nUse it in your AI app (run one of these once):\n" + "\n".join(connect_lines(d)))
    return 1 if failed else 0


def check_main(argv=None) -> int:
    from .mcp import Library, ToolError
    ap = argparse.ArgumentParser(prog="mindledger check", description="Was it said, word for word? Exit code 0: found, 1: not found.")
    ap.add_argument("quote")
    ap.add_argument("--data", type=Path, action="append", help="folder to look in; repeat it for several")
    a = ap.parse_args(argv)
    try:
        text = Library(a.data or [default_folder()]).check_quote(a.quote)
    except ToolError as e:
        print(f"{e}\nAdd a video first: mindledger add https://www.youtube.com/watch?v=...")
        return 2
    print(text)
    return 0 if text.startswith("FOUND") else 1
