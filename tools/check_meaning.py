"""List claims that may say the opposite of their quote (plain code, no AI, changes nothing).

  python3 tools/check_meaning.py                          # first channel, data/
  python3 tools/check_meaning.py --data data/<channel>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mindledger.ask import link  # noqa: E402
from mindledger.meaning import all_warnings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    d = ap.parse_args().data
    claims = [json.loads(l) for l in (d / "ledger" / "claims.jsonl").read_text().splitlines()]
    warnings = all_warnings(claims, d)
    print(f"{d}: {len(warnings)} of {len(claims)} claims may be reversed. Read the quote; most are fine.")
    for c in claims:
        if c["id"] in warnings:
            print(f"\n{c['id']}  ({warnings[c['id']]})\n  claim: {c['claim']}\n  quote: \"{c['quote']}\"\n  {link(c)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
