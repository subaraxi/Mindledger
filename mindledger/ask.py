"""Ask with proof: answer a question only with the speaker's own words, each quote found in a transcript.

  python3 -m mindledger ask "What does he think about psychiatrists?"

The AI only proposes. Plain code decides:
1. Code narrows 13,872 claims down to candidates: the map groups the AI picks from
   their labels, plus a word search (BM25) using the question and the AI's extra words.
2. The AI picks which candidates answer the question and writes a short summary,
   each summary sentence citing claim ids.
3. Code keeps a cited claim only if it was a candidate AND its quote is found again,
   word for word, in that video's transcript. A summary sentence is kept only if
   every id it cites survived. Everything dropped is listed.
   The meaning of the summary is NOT checked, and the answer says so.
4. If nothing survives, the answer is "not found", with how much was searched and
   how many spoken sentences sit outside every claim (so "not found" is honest).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from .llm import BACKENDS, DEFAULT_MODEL, LLM, LLMError, UsageLimit, default_model_for, parse_fallback
from .meaning import all_warnings
from .verify import STOPWORDS, TranscriptIndex, _stem, normalize

D = Path("data")
CACHE = D / "cache"   # shared by every channel
MAX_CANDIDATES = 400
BM25_TOP = 150
# Words that are part of asking, not of the topic; left out of the word check.
QUESTION_WORDS = {"say", "says", "said", "saying", "think", "thinks", "thought", "feel", "feels", "view", "views",
                  "opinion", "opinions", "favourite", "favorite", "tell", "talk", "talks", "mention", "mentions"}

S = {"type": "string"}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


ROUTE_SCHEMA = _obj({"groups": {"type": "array", "items": {"type": "integer"}},
                     "search_words": {"type": "array", "items": S}})
ANSWER_SCHEMA = _obj({
    "relevant": {"type": "array", "items": _obj({"id": S, "why": S})},
    "summary": {"type": "array", "items": _obj({"text": S, "ids": {"type": "array", "items": S}})},
})

ROUTE_SYSTEM = """You help search a ledger of claims a YouTube speaker made, organised into a mind map.
You get a question and the numbered list of map groups (theme > subtheme > group label, claim count).
Return the numbers of every group whose claims could help answer the question (be generous: up to 40),
and 5-15 extra search words or short phrases the speaker might have used (synonyms, related words,
everyday wording). Do not answer the question."""

ANSWER_SYSTEM = """You answer a question about what one YouTube speaker said, using ONLY the candidate claims given.
Each candidate is: id | upload date | claim | exact quote.
- In "relevant", list every candidate that directly bears on the question, with a short "why".
  Leave out ones that only share a word. If none bear on it, return an empty list.
- In "summary", write 1-6 short sentences answering the question in plain words, each citing the ids
  that support it. Say only what the cited quotes support. Note changes over time or contradictions
  if the dates show them. If nothing is relevant, return an empty summary.
- Never use ids that are not in the candidate list. Never add outside knowledge."""


# ---------------------------------------------------------------- plain-code search
# Noises, not topics. Other short words are kept: C, R, Go, AI, OS and UI are things people ask about.
NOISES = {"uh", "um", "oh", "ok", "ah", "eh", "hm", "mm", "im", "id"}


def topic_words(text: str) -> list[str]:
    return [w for w in normalize(text).split() if w not in STOPWORDS and w not in NOISES]


def tokens(text: str) -> list[str]:
    return [_stem(w) for w in topic_words(text)]


def query_tokens(text: str) -> set[str]:
    """The question's topic, without asking words ("think", "say") unless there is nothing else."""
    words = topic_words(text)
    return {_stem(w) for w in [w for w in words if w not in QUESTION_WORDS] or words}


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {k: Counter(tokens(v)) for k, v in docs.items()}
        self.len = {k: sum(c.values()) for k, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(self.tf)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def top(self, query: str, n: int) -> list[str]:
        q = query_tokens(query)
        scores = {}
        for k, c in self.tf.items():
            s = 0.0
            for w in q & c.keys():
                f = c[w]
                s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[k] / self.avg))
            if s > 0:
                scores[k] = s
        return sorted(scores, key=lambda k: (-scores[k], k))[:n]


# ---------------------------------------------------------------- data
def load(d: Path = D):
    claims = {}
    for line in (d / "ledger" / "claims.jsonl").read_text().splitlines():
        c = json.loads(line)
        claims[c["id"]] = c
    tree = json.loads((d / "map" / "tree.json").read_text())
    groups = [(f"{th['name']} > {s['name']} > {g['label']}", g["ids"])
              for th in tree["themes"] for s in th["subthemes"] for g in s["groups"]]
    outside = {"filler": 0, "unaccounted": 0, "sentences": 0, "videos": 0}
    for p in sorted((d / "claims").glob("*.json")):
        cv = json.loads(p.read_text())["coverage"]
        outside["videos"] += 1
        outside["sentences"] += cv["sentences"]
        outside["filler"] += cv["marked_filler"]
        outside["unaccounted"] += cv["unaccounted"]
    return claims, groups, outside


def candidates(group_ids: list[list[str]], bm25_ids: list[str], claims: dict, cap: int = MAX_CANDIDATES) -> list[str]:
    """Group picks first (in order), then word-search hits; unknown ids skipped, no duplicates."""
    out, seen = [], set()
    for k in [i for ids in group_ids for i in ids] + bm25_ids:
        if k in claims and k not in seen:
            seen.add(k)
            out.append(k)
            if len(out) >= cap:
                break
    return out


# ---------------------------------------------------------------- the judge
def check_answer(ans: dict, cand: set[str], claims: dict, quote_found) -> dict:
    """Plain code decides what of the AI's answer is shown. quote_found(claim) -> bool."""
    kept, dropped = [], []
    for r in ans["relevant"]:
        k = r["id"]
        if k not in cand:
            dropped.append({"id": k, "reason": "not a candidate (unknown or not offered)"})
        elif any(x["id"] == k for x in kept):
            continue
        elif not quote_found(claims[k]):
            dropped.append({"id": k, "reason": "quote not found again in the transcript"})
        else:
            kept.append({"id": k, "why": r["why"]})
    ok = {x["id"] for x in kept}
    summary, dropped_summary = [], []
    for s in ans["summary"]:
        if s["ids"] and all(i in ok for i in s["ids"]):
            summary.append(s)
        else:
            dropped_summary.append({"text": s["text"], "reason": "cites no kept claim" if not s["ids"]
                                    else f"cites {[i for i in s['ids'] if i not in ok]}, not kept"})
    kept.sort(key=lambda x: (claims[x["id"]]["upload_date"], claims[x["id"]]["start"]))
    return {"kept": kept, "dropped": dropped, "summary": summary, "dropped_summary": dropped_summary}


class QuoteChecker:
    def __init__(self, d: Path = D):
        self.d, self.idx = d, {}

    def __call__(self, c: dict) -> bool:
        v = c["video_id"]
        if v not in self.idx:
            p = self.d / "transcripts" / f"{v}.json"
            self.idx[v] = TranscriptIndex(json.loads(p.read_text())["sentences"]) if p.exists() else None
        return self.idx[v] is not None and self.idx[v].find(c["quote"]) is not None


# ---------------------------------------------------------------- output
def mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def link(c: dict) -> str:
    return f"https://www.youtube.com/watch?v={c['video_id']}&t={int(c['start'])}"


def fmt_date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def word_counts(question: str, extra: list[str], d: Path = D) -> tuple[int, dict[str, int]]:
    """Plain code: in how many spoken sentences (all transcripts, filler included) does each word occur?"""
    return count_words(question, extra, (normalize(s["text"]) for p in sorted((d / "transcripts").glob("*.json"))
                                         for s in json.loads(p.read_text())["sentences"]))


def count_words(question: str, extra: list[str], sentences) -> tuple[int, dict[str, int]]:
    """word_counts for sentences already normalised."""
    words = [w for w in topic_words(question) if w not in QUESTION_WORDS]
    words += [normalize(x) for x in extra if normalize(x)]
    words = list(dict.fromkeys(words))
    # Text is normalised, so words are split by spaces. Longer words match by their start ("tower" finds
    # "towers"); one- and two-letter words must match whole ("ai" is not in "aim").
    pats = {w: re.compile(rf"(?<!\S){re.escape(w)}" + (r"(?!\S)" if len(w) <= 2 else "")) for w in words}
    counts, total = dict.fromkeys(words, 0), 0
    for n in sentences:
        total += 1
        for w, pat in pats.items():
            if pat.search(n):
                counts[w] += 1
    shown = {"cplusplus": "c++", "csharp": "c#", "fsharp": "f#"}
    return total, {" ".join(shown.get(x, x) for x in w.split()): n for w, n in counts.items()}


def report(question: str, res: dict, claims: dict, searched: int, outside: dict, words=None, warnings=None) -> str:
    out = [f"QUESTION: {question}", ""]
    if not res["kept"]:
        out += [f"NOT FOUND among the {searched} claims (of {len(claims)}) picked by map groups + word search.",
                f"Limit: {outside['unaccounted']} of {outside['sentences']} spoken sentences are in no claim and "
                f"{outside['filler']} were marked filler."]
        if words:
            total, counts = words
            out.append(f"Word check over all {total} spoken sentences of {outside['videos']} videos "
                       f"(plain code, filler included; sentences containing the word):")
            out += [f"  {w}: {n}" for w, n in counts.items()]
    else:
        out.append("ANSWER (AI summary. Code checked that the quotes it cites are real; its meaning is not checked, so read them):")
        for s in res["summary"]:
            nums = ", ".join(f"[{[x['id'] for x in res['kept']].index(i) + 1}]" for i in s["ids"])
            out.append(f"  - {s['text']} {nums}")
        out += ["", f"PROOF: {len(res['kept'])} quotes, each found word for word in its transcript (oldest first):"]
        for n, x in enumerate(res["kept"], 1):
            c = claims[x["id"]]
            out += [f"  [{n}] {fmt_date(c['upload_date'])}  {c['title']}  at {mmss(c['start'])}",
                    f"      \"{c['quote']}\"",
                    f"      {link(c)}"]
            if (warnings or {}).get(x["id"]):
                out.append(f"      MAY BE REVERSED: {warnings[x['id']]}. The AI's note says: {c['claim']}")
    if res["dropped"] or res["dropped_summary"]:
        out += ["", "REMOVED BY THE CHECK:"]
        out += [f"  - claim {x['id']}: {x['reason']}" for x in res["dropped"]]
        out += [f"  - summary \"{x['text']}\": {x['reason']}" for x in res["dropped_summary"]]
    return "\n".join(out)


def ask(llm: LLM, question: str, d: Path = D) -> tuple[str, dict]:
    claims, groups, outside = load(d)
    listing = "\n".join(f"{n} | {path} ({len(ids)})" for n, (path, ids) in enumerate(groups))
    route = llm.ask_json(ROUTE_SYSTEM, f"QUESTION: {question}\n\nGROUPS:\n{listing}\n", ROUTE_SCHEMA, label="ask:route")
    picked = [groups[n][1] for n in route["groups"] if 0 <= n < len(groups)]
    bm = BM25({k: f"{c['claim']} {c['quote']}" for k, c in claims.items()})
    hits = bm.top(" ".join([question] + route["search_words"]), BM25_TOP)
    cand = candidates(picked, hits, claims)
    lines = "\n".join(f"{k} | {fmt_date(claims[k]['upload_date'])} | {claims[k]['claim']} | {claims[k]['quote']}"
                      for k in cand)
    ans = llm.ask_json(ANSWER_SYSTEM, f"QUESTION: {question}\n\nCANDIDATES:\n{lines}\n", ANSWER_SCHEMA, label="ask:answer")
    res = check_answer(ans, set(cand), claims, QuoteChecker(d))
    record = {"question": question, "groups": [groups[n][0] for n in route["groups"] if 0 <= n < len(groups)],
              "search_words": route["search_words"], "candidates": len(cand), **res}
    words = None if res["kept"] else word_counts(question, route["search_words"], d)
    if words:
        record["sentences_total"], record["word_counts"] = words
    warnings = all_warnings([claims[x["id"]] for x in res["kept"]], d)
    record.update(view(res, claims, outside, warnings))
    return report(question, res, claims, len(cand), outside, words, warnings), record


def view(res: dict, claims: dict, outside: dict, warnings: dict | None = None) -> dict:
    """What a page needs to show the answer: numbered quotes with their proof, summary lines with numbers."""
    order = [x["id"] for x in res["kept"]]
    quotes = [{"n": n, "id": x["id"], "why": x["why"], "date": fmt_date(claims[x["id"]]["upload_date"]),
               "title": claims[x["id"]]["title"], "at": mmss(claims[x["id"]]["start"]),
               "quote": claims[x["id"]]["quote"], "claim": claims[x["id"]]["claim"], "link": link(claims[x["id"]]),
               "warning": (warnings or {}).get(x["id"])}
              for n, x in enumerate(res["kept"], 1)]
    lines = [{"text": s["text"], "refs": [order.index(i) + 1 for i in s["ids"]]} for s in res["summary"]]
    return {"quotes": quotes, "lines": lines, "claims_total": len(claims), "outside": outside}


def answer_path(question: str, d: Path = D) -> Path:
    return d / "answers" / (hashlib.sha256(question.encode()).hexdigest()[:12] + ".json")


def save_answer(record: dict, d: Path = D) -> Path:
    out = answer_path(record["question"], d)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mindledger ask")
    ap.add_argument("question")
    ap.add_argument("--backend", choices=list(BACKENDS), default="claude-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback", default=None, help="comma-separated fallback CLI list")
    ap.add_argument("--cli-cmd", default=None, help="command template for custom-cli")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--data", type=Path, default=D, help="the channel's folder (default data/)")
    a = ap.parse_args(argv)
    d = a.data
    model = a.model or (None if a.backend == "auto" else default_model_for(a.backend))
    llm_kwargs = {}
    fb = parse_fallback(a.fallback)
    if fb:
        llm_kwargs["fallback"] = fb
    if a.cli_cmd:
        llm_kwargs["cli_cmd"] = a.cli_cmd
    llm = LLM(a.backend, model, CACHE, d / "costs.jsonl", a.effort, **llm_kwargs)
    try:
        text, record = ask(llm, a.question, d)
    except UsageLimit as e:
        print(f"STOPPED: Claude usage limit ({e}). Ask again after the reset.")
        return 2
    except LLMError as e:
        print(f"FAILED: {e}")
        return 1
    except FileNotFoundError as e:
        print(f"{e.filename} does not exist: {d} has no claims yet, so there is nothing to answer from.\n"
              "`ask` needs a channel processed with `mindledger pilot`. To check a quote, use `mindledger check`.")
        return 1
    out = save_answer(record, d)
    print(text)
    print(f"\n(saved: {out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
