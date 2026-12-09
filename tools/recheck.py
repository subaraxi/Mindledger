"""Recheck a channel's finished run with plain code (no AI).

  python3 tools/recheck.py                          # first channel, data/
  python3 tools/recheck.py --data data/<channel>

1. Every ledger quote is found again, word for word, in its video's transcript.
2. Every ledger claim id is placed exactly once in the map (map/tree.json).
Exit 0 only if both hold.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mindledger.verify import TranscriptIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    d = ap.parse_args().data
    claims = [json.loads(l) for l in (d / "ledger" / "claims.jsonl").read_text().splitlines()]
    idx, missing = {}, []
    for c in claims:
        v = c["video_id"]
        if v not in idx:
            p = d / "transcripts" / f"{v}.json"
            idx[v] = TranscriptIndex(json.loads(p.read_text())["sentences"]) if p.exists() else None
        if idx[v] is None or idx[v].find(c["quote"]) is None:
            missing.append(c["id"])
    tree = json.loads((d / "map" / "tree.json").read_text())
    placed = Counter(i for th in tree["themes"] for s in th["subthemes"] for g in s["groups"] for i in g["ids"])
    ids = {c["id"] for c in claims}
    not_placed = sorted(ids - set(placed))
    twice = sorted(k for k, n in placed.items() if n > 1)
    unknown = sorted(set(placed) - ids)
    print(f"{d}: {len(idx)} videos, {len(claims)} ledger claims")
    print(f"quotes found again in transcript: {len(claims) - len(missing)}/{len(claims)}  missing: {missing[:10]}")
    print(f"placed in map exactly once: {sum(1 for k in ids if placed[k] == 1)}/{len(ids)}  "
          f"not placed: {len(not_placed)}  placed twice: {len(twice)}  unknown ids in map: {len(unknown)}")
    return 0 if not (missing or not_placed or twice or unknown) else 1


if __name__ == "__main__":
    sys.exit(main())
