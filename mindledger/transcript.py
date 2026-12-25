"""Parse YouTube WebVTT subtitles into timed words, then into numbered sentences.

YouTube automatic captions are "rolling": each line is shown twice, first while
it is being typed (with per-word <timestamp><c>word</c> tags), then again as
settled context above the next line. Reading every cue naively doubles the text.
This parser emits each line exactly once, with a time for every word.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

TIMING = re.compile(r"^(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})")
INLINE_TS = re.compile(r"<(\d{2}:\d{2}:\d{2}\.\d{3})>")
TAG = re.compile(r"</?[^>]+>")

# A sentence longer than this is split, so one run-on caption cannot hide a gap.
MAX_SENTENCE_WORDS = 45


def ts_to_seconds(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def seconds_to_clock(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@dataclass
class Word:
    text: str
    start: float


def _cues(vtt: str):
    """Yield (start, end, [raw text lines]) for every cue."""
    block: list[str] = []
    # Only a truly empty line ends a cue. YouTube puts lines holding one space
    # *inside* cues; treating those as breaks loses the first line of a video.
    for line in vtt.splitlines() + [""]:
        if line == "":
            if block:
                for i, ln in enumerate(block):
                    m = TIMING.match(ln)
                    if m:
                        yield ts_to_seconds(m.group(1)), ts_to_seconds(m.group(2)), block[i + 1 :]
                        break
                block = []
        else:
            block.append(line)


def _words_from_line(raw: str, cue_start: float) -> list[Word]:
    """Split one caption line into words, using inline timestamps when present."""
    words: list[Word] = []
    current = cue_start
    pos = 0
    for m in INLINE_TS.finditer(raw):
        chunk = TAG.sub("", raw[pos : m.start()])
        words += [Word(w, current) for w in chunk.split()]
        current = ts_to_seconds(m.group(1))
        pos = m.end()
    words += [Word(w, current) for w in TAG.sub("", raw[pos:]).split()]
    return words


def parse_vtt(vtt: str) -> list[Word]:
    rolling = "<c>" in vtt
    words: list[Word] = []
    last_emitted = None
    for start, end, lines in _cues(vtt):
        lines = [ln for ln in lines if ln.strip()]
        if not lines:
            continue
        if rolling:
            # The new text is always the last line. 10 ms "settled" cues only repeat it.
            if end - start < 0.05:
                continue
            raw = lines[-1]
            plain = " ".join(TAG.sub("", raw).split())
            if not plain or plain == last_emitted:
                continue
            words += _words_from_line(raw, start)
            last_emitted = plain
        else:
            plain = " ".join(TAG.sub("", " ".join(lines)).split())
            if not plain or plain == last_emitted:
                continue
            words += [Word(w, start) for w in plain.split()]
            last_emitted = plain
    return words


def to_sentences(words: list[Word]) -> list[dict]:
    sentences: list[dict] = []
    buf: list[Word] = []

    def flush():
        if buf:
            sentences.append(
                {"i": len(sentences), "start": round(buf[0].start, 2), "text": " ".join(w.text for w in buf)}
            )
            buf.clear()

    for w in words:
        buf.append(w)
        if re.search(r"[.?!؟۔。！？।][\"')\]」』”’»]*$", w.text) or len(buf) >= MAX_SENTENCE_WORDS:
            flush()
    flush()
    return sentences


def pick_vtt(raw_dir: Path, video_id: str) -> Path | None:
    """Prefer human-made English subtitles, then automatic ones."""
    for name in (f"{video_id}.en.vtt", f"{video_id}.en-US.vtt", f"{video_id}.en-GB.vtt", f"{video_id}.en-orig.vtt"):
        p = raw_dir / name
        if p.exists():
            return p
    found = sorted(raw_dir.glob(f"{video_id}.*.vtt"))
    return found[0] if found else None


def build_transcript(raw_dir: Path, video_id: str, vtt_path: Path | None = None) -> dict:
    vtt_path = vtt_path or pick_vtt(raw_dir, video_id)
    if vtt_path is None:
        raise FileNotFoundError(f"no subtitles for {video_id} in {raw_dir}")
    info_path = raw_dir / f"{video_id}.info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    words = parse_vtt(vtt_path.read_text(encoding="utf-8"))
    manual = bool(info.get("subtitles", {}).get("en"))
    return {
        "video_id": video_id,
        "title": info.get("title", video_id),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "subtitle_file": vtt_path.name,
        "subtitle_kind": "manual" if manual else "automatic",
        "word_count": len(words),
        "sentences": to_sentences(words),
    }
