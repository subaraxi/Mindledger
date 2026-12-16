"""Transcribe a video's own audio with Whisper, instead of YouTube's automatic captions.

  download_audio()  system python3 + tools/yt-dlp -f bestaudio  ->  data/audio/<id>.<ext>
  Whisper           .venv/bin/python -m mindledger.asr --worker   (faster-whisper on the NVIDIA GPU)
  output            data/transcripts/<id>.json, same format as transcript.py, subtitle_kind "whisper-large-v3"

faster-whisper lives only in the project .venv/, so the main program (system python3)
starts one long-lived worker process and sends it one job per line. The model is
loaded once and stays on the GPU for the whole run.

The container has no CUDA driver of its own: libcuda.so.1 comes from the host
(/run/host/usr/lib64). cuBLAS and cuDNN come from the nvidia-* pip packages in .venv/.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .transcript import Word, to_sentences

MODEL = "large-v3"
KIND = f"whisper-{MODEL}"
# int8 weights, float16 maths: 3.3x faster than float16 on the GTX 1660 Ti (35 s vs 114 s for the
# first 3 min of lc6SAUE4uDg), same text. float16 ran at 0.63x real time.
COMPUTE = "int8_float16"
VENV_PY = Path(".venv/bin/python")
HOST_LIB = Path("/run/host/usr/lib64")
YTDLP = [sys.executable, "tools/yt-dlp"] if Path("tools/yt-dlp").exists() else ["yt-dlp"]


# ---------- pure conversion (tested in tests/test_asr.py; no faster-whisper needed) ----------

def words_from_segments(segments) -> list[Word]:
    """faster-whisper segments (with .words) -> transcript Words, in order.

    Whisper words carry their leading space (" so.") and sometimes are only
    punctuation or empty; those are joined onto the previous word.
    """
    words: list[Word] = []
    for seg in segments:
        seg_words = getattr(seg, "words", None)
        if not seg_words:  # no word timings: fall back to the segment text at the segment start
            words += [Word(w, float(seg.start)) for w in seg.text.split()]
            continue
        for w in seg_words:
            text = w.word.strip()
            if not text:
                continue
            if words and not any(ch.isalnum() for ch in text):
                words[-1].text += text
                continue
            # A "word" can hold two tokens ("U. S."); keep one Word per space-separated piece.
            for piece in text.split():
                words.append(Word(piece, float(w.start)))
    return words


# ---------- repetition loops (Whisper's known failure: one phrase written again and again) ----------
# A run of identical consecutive sentences is a loop when it is either
#   - too fast to be real: more than MAX_WORDS_PER_SEC words per second over the run, or
#   - too long: MAX_REPEATS or more copies.
# Seen 3 Dec 2026: "Why?" x86 in 24 s (RYMjwZVLAT0); "He told me that he was a rich man." x3 in 0.18 s (bwefTipzNZs).
# Not a loop: "Exactly." x3 over 1.2 s (bwefTipzNZs) - a person can say that.
MAX_WORDS_PER_SEC = 6.0
MAX_REPEATS = 5


def _same(a: str, b: str) -> bool:
    norm = lambda x: " ".join("".join(ch for ch in x.lower() if ch.isalnum() or ch == " ").split())
    return norm(a) == norm(b)


def find_loops(sentences: list[dict]) -> list[tuple[int, int]]:
    """(first, last) list indexes of every looping run of identical sentences."""
    loops, i = [], 0
    while i < len(sentences):
        j = i
        while j + 1 < len(sentences) and _same(sentences[j + 1]["text"], sentences[i]["text"]):
            j += 1
        run = j - i + 1
        if run >= 2:
            span = sentences[j]["start"] - sentences[i]["start"]
            words = (run - 1) * len(sentences[i]["text"].split())  # words that must fit between first and last start
            if run >= MAX_REPEATS or words > MAX_WORDS_PER_SEC * span:
                loops.append((i, j))
        i = j + 1
    return loops


def loop_window(sentences: list[dict], first: int, last: int, audio_end: float, min_len: float = 10.0) -> tuple[float, float]:
    """Audio stretch to transcribe again: from the sentence before the loop to the first sentence
    after it, widened forward to at least min_len seconds."""
    t0 = sentences[first - 1]["start"] if first > 0 else 0.0
    k = last + 1
    t1 = sentences[k]["start"] if k < len(sentences) else audio_end
    while t1 - t0 < min_len and k + 1 < len(sentences):
        k += 1
        t1 = sentences[k]["start"]
    if t1 - t0 < min_len:
        t1 = audio_end
    return t0, t1


def splice_words(words: list[Word], redo: list[Word], t0: float, t1: float) -> list[Word]:
    """Replace the words starting in [t0, t1) with `redo` (already shifted to absolute times)."""
    return [w for w in words if w.start < t0] + redo + [w for w in words if w.start >= t1]


def collapse_loops(sentences: list[dict]) -> tuple[list[dict], list[dict]]:
    """Last resort: keep one copy of each looping run. Returns (sentences renumbered, what was removed)."""
    drop, removed = set(), []
    for first, last in find_loops(sentences):
        drop.update(range(first + 1, last + 1))
        removed.append({"start": sentences[first]["start"], "text": sentences[first]["text"], "copies_removed": last - first})
    kept = [dict(s, i=n) for n, s in enumerate(s for k, s in enumerate(sentences) if k not in drop)]
    return kept, removed


def build_whisper_transcript(video_id: str, segments, info: dict) -> dict:
    return build_from_words(video_id, words_from_segments(segments), info)


def build_from_words(video_id: str, words: list[Word], info: dict) -> dict:
    return {
        "video_id": video_id,
        "title": info.get("title", video_id),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "subtitle_file": None,
        "subtitle_kind": KIND,
        "word_count": len(words),
        "sentences": to_sentences(words),
    }


# ---------- audio download (system python3) ----------

JS_RUNTIME_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deno", ("deno",)),
    ("node", ("node",)),
    ("quickjs", ("qjs", "quickjs")),
    ("bun", ("bun",)),
)


def _js_runtime_fallback_dirs() -> list[Path]:
    home = Path.home()
    return [
        home / ".local" / "share" / "fnm" / "aliases" / "default" / "bin",
        home / ".local" / "bin",
        home / ".deno" / "bin",
        home / ".bun" / "bin",
    ]


def detect_js_runtimes() -> list[tuple[str, str]]:
    """Detect installed JS runtimes in PATH or user fallback dirs, in yt-dlp priority order."""
    found: list[tuple[str, str]] = []
    fallback_dirs = _js_runtime_fallback_dirs()
    for runtime, binaries in JS_RUNTIME_CANDIDATES:
        resolved: str | None = None
        for binary in binaries:
            path = shutil.which(binary)
            if path:
                resolved = path
                break
        if resolved is None:
            for d in fallback_dirs:
                for binary in binaries:
                    cand = d / binary
                    if cand.is_file() and os.access(cand, os.X_OK):
                        resolved = str(cand)
                        break
                if resolved is not None:
                    break
        if resolved is not None:
            found.append((runtime, resolved))
    return found


def resolve_cookies(cookies: str | Path | None = None) -> str | None:
    raw = str(cookies).strip() if cookies is not None else os.environ.get("MINDLEDGER_YT_COOKIES", "").strip()
    return raw or None


def build_audio_download_cmd(
    video_id: str,
    audio_dir: Path,
    raw_dir: Path,
    *,
    cookies: str | Path | None = None,
    js_runtimes: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Build the yt-dlp audio download command without brittle itag numbers or client switching."""
    cmd = list(YTDLP) + [
        "-4",
        "-f", "bestaudio",
        "--no-warnings",
        "-q",
        "--sleep-requests", "1",
        "--sleep-interval", "3",
        "--max-sleep-interval", "8",
    ]
    runtimes = detect_js_runtimes() if js_runtimes is None else js_runtimes
    for runtime, path in runtimes:
        cmd += ["--js-runtimes", f"{runtime}:{path}" if path else runtime]
    cookie_path = resolve_cookies(cookies)
    if cookie_path:
        cmd += ["--cookies", cookie_path]
    cmd += ["-o", str(audio_dir / "%(id)s.%(ext)s")]
    if not (raw_dir / f"{video_id}.info.json").exists():
        cmd += ["--write-info-json", "-o", f"infojson:{raw_dir / '%(id)s'}"]
    cmd.append(f"https://www.youtube.com/watch?v={video_id}")
    return cmd


def audio_path(audio_dir: Path, video_id: str) -> Path | None:
    found = [p for p in sorted(audio_dir.glob(f"{video_id}.*")) if not p.name.endswith((".part", ".ytdl", ".json"))]
    return found[0] if found else None


def download_audio(
    video_id: str,
    audio_dir: Path,
    raw_dir: Path,
    pause: float = 20,
    cookies: str | Path | None = None,
) -> Path | None:
    """One video, audio only, plus info.json for title/date. No client switching: if YouTube
    refuses, we report it and the caller decides when to pause; a later run picks up where this one ended."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    have = audio_path(audio_dir, video_id)
    if have:
        return have
    cmd = build_audio_download_cmd(video_id, audio_dir, raw_dir, cookies=cookies)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    got = audio_path(audio_dir, video_id)
    if got is None:
        stderr = proc.stderr.strip()
        raise DownloadError(f"{video_id}: audio download failed: {stderr[-300:]}", stderr=stderr)
    time.sleep(pause)  # slow and polite: one video at a time with a pause after each
    return got


class DownloadError(RuntimeError):
    def __init__(self, message: str, *, is_http_403: bool | None = None, stderr: str = ""):
        super().__init__(message)
        self.stderr = stderr
        if is_http_403 is None:
            text = f"{message}\n{stderr}".lower()
            self.is_http_403 = "403" in text and ("http" in text or "forbidden" in text)
        else:
            self.is_http_403 = is_http_403


# ---------- worker (runs inside .venv) ----------

def _lib_env() -> dict:
    """LD_LIBRARY_PATH for the worker: host libcuda + pip cuBLAS/cuDNN."""
    venv = VENV_PY.absolute().parent.parent  # not resolve(): .venv/bin/python is a symlink to /usr/bin
    host = venv / "hostcuda"
    host.mkdir(exist_ok=True)
    for name in ("libcuda.so.1", "libnvidia-ptxjitcompiler.so.1", "libnvidia-nvvm.so.4"):
        src, dst = HOST_LIB / name, host / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    site = next((venv / "lib").glob("python3*/site-packages"))
    dirs = [str(host)] + [str(p) for p in sorted((site / "nvidia").glob("*/lib"))]
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(dirs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    return env


class WorkerStartError(RuntimeError):
    """Whisper cannot start at all: stop the whole run (not one video)."""


IN_CONTAINER_HINT = ("Whisper's .venv/ only works with the Python it was built with. Run Mindledger in the same "
                     "system or container where you created .venv/ (see README).")


class Whisper:
    """Long-lived worker process. One JSON line in, one JSON line out per video."""

    def __init__(self):
        if not VENV_PY.exists():
            raise WorkerStartError("no .venv/: python3 -m venv .venv && .venv/bin/pip install faster-whisper "
                               "nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
        try:
            self.p = subprocess.Popen([str(VENV_PY), "-m", "mindledger.asr", "--worker"], env=_lib_env(),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        except OSError as e:  # e.g. .venv/bin/python points at a Python this system does not have
            raise WorkerStartError(f"cannot run {VENV_PY}: {e}. " + IN_CONTAINER_HINT) from e
        hello = json.loads(self.p.stdout.readline() or '{"error": "worker died while loading the model"}')
        if "error" in hello:
            raise WorkerStartError(hello["error"] + ". " + IN_CONTAINER_HINT)
        self.device = hello

    def transcribe(self, video_id: str, audio: Path, info: dict, out: Path) -> dict:
        self.p.stdin.write(json.dumps({"id": video_id, "audio": str(audio), "info": info, "out": str(out)}) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline() or '{"error": "worker died"}')
        if "error" in r:
            raise RuntimeError(f"{video_id}: {r['error']}")
        return r

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            self.p.wait(timeout=60)


def _transcribe_with_repair(model, job):
    """Transcribe; for each repetition loop, transcribe that stretch again without conditioning
    on earlier text (the usual cure); if a loop is still there, keep one copy. Every repair
    is listed in the transcript under "repairs"."""
    from faster_whisper.audio import decode_audio

    audio = decode_audio(job["audio"])
    end = len(audio) / 16000
    opts = dict(word_timestamps=True, vad_filter=True, hallucination_silence_threshold=2.0)
    segments, info = model.transcribe(audio, **opts)
    words = words_from_segments(list(segments))
    repairs = []
    t = build_from_words(job["id"], words, job["info"])
    for first, last in reversed(find_loops(t["sentences"])):  # from the end, so earlier times stay valid
        s = t["sentences"]
        t0, t1 = loop_window(s, first, last, end)
        seg2, _ = model.transcribe(audio[int(t0 * 16000):int(t1 * 16000)], condition_on_previous_text=False, **opts)
        redo = [Word(w.text, round(w.start + t0, 2)) for w in words_from_segments(list(seg2))]
        repairs.append({"action": "retranscribed", "from": round(t0, 2), "to": round(t1, 2),
                        "repeated": s[first]["text"], "copies": last - first + 1})
        words = splice_words(words, redo, t0, t1)
    t = build_from_words(job["id"], words, job["info"])
    t["sentences"], removed = collapse_loops(t["sentences"])
    repairs += [{"action": "collapsed", **r} for r in removed]
    t["word_count"] = sum(len(x["text"].split()) for x in t["sentences"])
    t["repairs"] = repairs
    return t, info


def _worker() -> int:
    """Read jobs from stdin. All human-readable logging goes to stderr; stdout is the protocol."""
    import ctranslate2
    from faster_whisper import WhisperModel

    try:
        n_gpu = ctranslate2.get_cuda_device_count()
        if n_gpu < 1:
            raise RuntimeError("ctranslate2 sees no CUDA device")
        model = WhisperModel(MODEL, device="cuda", compute_type=COMPUTE)
    except Exception as e:  # report, never fall back to CPU silently
        print(json.dumps({"error": f"GPU/model load failed: {e}"}), flush=True)
        return 1
    print(json.dumps({"device": "cuda", "cuda_devices": n_gpu, "compute_type": COMPUTE, "model": MODEL}), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            t0 = time.time()
            t, info = _transcribe_with_repair(model, job)
            t["language"], t["language_probability"] = info.language, round(info.language_probability, 3)
            if not t.get("duration"):
                t["duration"] = round(info.duration)
            out = Path(job["out"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(t, ensure_ascii=False, indent=1))
            print(json.dumps({"ok": str(out), "seconds": round(time.time() - t0, 1),
                              "audio_seconds": round(info.duration, 1), "sentences": len(t["sentences"])}), flush=True)
        except Exception as e:
            print(json.dumps({"error": repr(e)}), flush=True)
    return 0


if __name__ == "__main__" and "--worker" in sys.argv:
    sys.exit(_worker())
