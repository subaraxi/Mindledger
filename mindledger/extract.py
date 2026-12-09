"""Ask the model to split a transcript into atomic claims, then let verify.py judge them.

Design choices, each tied to a known failure of language models:
- Chunks of ~50 sentences, never a whole channel at once ("Lost in the Middle",
  Liu et al., TACL 2024: models miss what sits in the middle of long inputs).
- One idea per claim, each tied to an exact quote (FActScore, Min et al., EMNLP 2023;
  Claimify, Metropolitansky & Larson, ACL 2025: atomic, source-checked claims).
- Every sentence must end up in a claim or be explicitly marked filler; the rest are
  sent back for a second pass. Coverage is a measured number.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .llm import LLM
from .transcript import seconds_to_clock
from .verify import coverage, verify_claims

CHUNK = 50
CONTEXT = 4
KINDS = ["claim", "argument", "story", "example", "definition", "advice", "observation", "question", "prediction"]

SYSTEM = """You are a meticulous archivist. You turn a spoken transcript into a ledger of atomic claims.

You never add, judge, correct, soften, summarise or explain. You record what the speaker says,
including views you disagree with, jokes, stories, personal history and contradictions.

Rules for every claim:
- One idea per claim. Split compound statements.
- "claim": one plain sentence, written in the speaker's own words as far as possible, first person kept
  as the speaker ("I", "we", "people") or attributed as "The speaker". No words like "argues",
  "suggests", "interestingly", no evaluation, no facts that are not in the quote.
- "quote": an exact, contiguous, word-for-word copy from the transcript text (copy the words, keep them
  in order; punctuation may differ). Use the shortest stretch that carries the idea, usually 1-3
  sentences. Never stitch separate parts together and never fix the speaker's grammar.
- "sentence_ids": the [s#] numbers the quote comes from.
- Stories and examples count: record them as kind "story" or "example".

Account for every numbered sentence in the TRANSCRIPT section: each one must be inside some claim's
quote or listed in "filler" (only greetings, sign-offs, requests to subscribe, pure verbal fillers or
false starts that carry no content). When in doubt it is content, not filler.
Sentences in the CONTEXT section are for understanding only; do not extract from them."""

SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "kind": {"type": "string", "enum": KINDS},
                    "quote": {"type": "string"},
                    "sentence_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["claim", "kind", "quote", "sentence_ids"],
                "additionalProperties": False,
            },
        },
        "filler": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "why": {"type": "string"}},
                "required": ["i", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims", "filler"],
    "additionalProperties": False,
}


def _fmt(s: dict) -> str:
    return f"[s{s['i']} @{seconds_to_clock(s['start'])}] {s['text']}"


def _prompt(t: dict, target: list[dict], context: list[dict], retry: bool) -> str:
    head = f'Video: "{t["title"]}" ({t["upload_date"]})\n'
    if retry:
        head += ("\nA first pass missed the sentences below. Extract every idea they contain "
                 "(or mark true filler). Earlier claims are already recorded; do not repeat them.\n")
    ctx = "\n".join(_fmt(s) for s in context) or "(none)"
    body = "\n".join(_fmt(s) for s in target)
    return f"{head}\nCONTEXT (read only):\n{ctx}\n\nTRANSCRIPT (extract from these):\n{body}\n"


def _ask(llm: LLM, t: dict, target: list[dict], retry: bool, n: int) -> dict:
    by_id = {s["i"]: s for s in t["sentences"]}
    first = target[0]["i"]
    context = [by_id[i] for i in range(max(0, first - CONTEXT), first) if i in by_id]
    label = f"{t['video_id']}:{'retry' if retry else 'pass1'}:{n}"
    return llm.ask_json(SYSTEM, _prompt(t, target, context, retry), SCHEMA, label=label)


def extract_video(llm: LLM, t: dict, workers: int = 4, max_retries: int = 2) -> dict:
    sents = t["sentences"]
    chunks = [sents[i : i + CHUNK] for i in range(0, len(sents), CHUNK)]
    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(lambda a: _ask(llm, t, a[1], False, a[0]), enumerate(chunks)))

    proposed = [c for a in answers for c in a["claims"]]
    filler = [f for a in answers for f in a["filler"]]
    result = verify_claims(t, proposed)
    cov = coverage(t, result["accepted"], filler)
    passes = [{"pass": 1, "proposed": len(proposed), "accepted": len(result["accepted"]),
               "rejected": len(result["rejected"]), "unaccounted_after": cov["unaccounted"]}]

    for r in range(max_retries):
        if not cov["unaccounted_ids"]:
            break
        by_id = {s["i"]: s for s in sents}
        missing = [by_id[i] for i in cov["unaccounted_ids"]]
        groups, cur = [], [missing[0]]
        for s in missing[1:]:
            if s["i"] - cur[-1]["i"] <= 2 and len(cur) < CHUNK:
                # keep a gap sentence or two so the quote can stay contiguous
                cur += [by_id[j] for j in range(cur[-1]["i"] + 1, s["i"])] + [s]
            else:
                groups.append(cur)
                cur = [s]
        groups.append(cur)
        with ThreadPoolExecutor(workers) as pool:
            extra = list(pool.map(lambda a: _ask(llm, t, a[1], True, f"{r}-{a[0]}"), enumerate(groups)))
        new_props = [c for a in extra for c in a["claims"]]
        filler += [f for a in extra for f in a["filler"]]
        proposed += new_props
        result = verify_claims(t, proposed)
        cov = coverage(t, result["accepted"], filler)
        passes.append({"pass": r + 2, "proposed": len(new_props), "accepted": len(result["accepted"]),
                       "rejected": len(result["rejected"]), "unaccounted_after": cov["unaccounted"]})

    covered = {i for c in result["accepted"] for i in c["sentence_ids"]}
    filler_kept = {f["i"]: f for f in filler if f["i"] not in covered}
    for n, c in enumerate(sorted(result["accepted"], key=lambda c: (c["sentence_ids"][0], c["start"]))):
        c["id"] = f"{t['video_id']}#{n:04d}"
        c["video_id"] = t["video_id"]
    return {
        "video_id": t["video_id"],
        "title": t["title"],
        "upload_date": t["upload_date"],
        "url": t["url"],
        "claims": sorted(result["accepted"], key=lambda c: c["id"]),
        "rejected": result["rejected"],
        "filler": sorted(filler_kept.values(), key=lambda f: f["i"]),
        "coverage": cov,
        "passes": passes,
    }
