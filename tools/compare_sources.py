"""Compare Whisper transcripts with both YouTube caption tracks, word by word.

  python3 tools/compare_sources.py lc6SAUE4uDg cSdtYm6VJuk --find desert

For each video it prints how many words of each caption track line up with Whisper
(difflib matching blocks, lower-cased, punctuation removed), and with --find shows
the sentence holding that word in each source.
"""

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mindledger.transcript import parse_vtt  # noqa: E402

D = Path("data")


def norm(words):
    return [w for w in (re.sub(r"[^\w']", "", x.lower()) for x in words) if w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--find", action="append", default=[])
    a = ap.parse_args()
    for vid in a.ids:
        w = json.loads((D / "transcripts" / f"{vid}.json").read_text())
        ww = norm(" ".join(s["text"] for s in w["sentences"]).split())
        print(f"== {vid}  whisper: {w['subtitle_kind']}, language {w.get('language')} "
              f"(p={w.get('language_probability')}), {len(ww)} words")
        for track in ("en", "en-orig"):
            p = D / "raw" / f"{vid}.{track}.vtt"
            if not p.exists():
                print(f"   {track:8} missing")
                continue
            cw = norm(x.text for x in parse_vtt(p.read_text(encoding="utf-8")))
            same = sum(b.size for b in difflib.SequenceMatcher(None, cw, ww, autojunk=False).get_matching_blocks())
            print(f"   {track:8} {len(cw):6} words, {same} in the same order as Whisper "
                  f"= {100 * same / max(len(cw), 1):.1f}% of caption words")
        for word in a.find:
            for name, sents in (("captions (pilot)", D / "captions_run" / "transcripts" / f"{vid}.json"),
                                ("whisper", D / "transcripts" / f"{vid}.json")):
                if not sents.exists():
                    continue
                for s in json.loads(sents.read_text())["sentences"]:
                    if word.lower() in s["text"].lower():
                        print(f"   [{name}] {s['start']:.0f}s: {s['text']}")


if __name__ == "__main__":
    main()
