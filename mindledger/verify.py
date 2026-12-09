"""The judge. Plain code, no AI: it decides which proposed claims enter the ledger.

Rules
1. A claim's quote must appear word for word in the transcript (after normalising
   case, punctuation and apostrophes). Otherwise it is rejected: that is how
   invented content is kept out.
2. The sentences a verified quote touches count as covered. Coverage is measured,
   not trusted.
3. A claim whose wording drifts far from its quote is kept but flagged for review
   (support score), because the claim line is the only text the AI writes itself.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = set(
    """a an the and or but if then so of to in on at by for with from as is are was were be been being
    it its this that these those i you he she we they me him her us them my your his our their
    do does did not no yes can could would should will just very really also than there here what
    which who whom whose when where why how all any some more most such only own same too about into
    over under again further once have has had having am get got like because people""".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = text.replace("'", "")
    return " ".join(text.split())


def _stem(w: str) -> str:
    return w[:5]


def support_score(claim: str, quote: str) -> float:
    """Share of the claim's content words that also occur in the quote (crude stems)."""
    cw = [w for w in normalize(claim).split() if w not in STOPWORDS and len(w) > 2]
    if not cw:
        return 1.0
    qw = {_stem(w) for w in normalize(quote).split()}
    return round(sum(1 for w in cw if _stem(w) in qw) / len(cw), 2)


class TranscriptIndex:
    """Normalised full text plus a map from character offset to sentence number."""

    def __init__(self, sentences: list[dict]):
        parts, owner = [], []
        for s in sentences:
            n = normalize(s["text"])
            if not n:
                continue
            if parts:
                parts.append(" ")
                owner.append(s["i"])
            parts.append(n)
            owner.extend([s["i"]] * len(n))
        self.text = "".join(parts)
        self.owner = owner
        self.by_id = {s["i"]: s for s in sentences}

    def find(self, quote: str, near: list[int] | None = None) -> list[int] | None:
        """Return the sentence ids a quote spans, or None if it is not in the transcript.
        If it occurs several times, take the occurrence closest to the cited sentences."""
        q = normalize(quote)
        if not q:
            return None
        starts, pos = [], self.text.find(q)
        while pos != -1:
            starts.append(pos)
            pos = self.text.find(q, pos + 1)
        if not starts:
            return None
        if near:
            target = min(near)
            starts.sort(key=lambda p: abs(self.owner[p] - target))
        p = starts[0]
        return sorted(set(self.owner[p : p + len(q)]))


def verify_claims(transcript: dict, proposed: list[dict], min_quote_words: int = 4) -> dict:
    idx = TranscriptIndex(transcript["sentences"])
    accepted, rejected = [], []
    seen_quotes = set()
    for c in proposed:
        quote = c.get("quote", "").strip()
        nq = normalize(quote)
        whole_sentence = any(normalize(s["text"]) == nq for s in transcript["sentences"])
        if len(nq.split()) < (2 if whole_sentence else min_quote_words):
            rejected.append({**c, "reason": "quote too short"})
            continue
        span = idx.find(quote, near=c.get("sentence_ids"))
        if span is None:
            rejected.append({**c, "reason": "quote not found in transcript"})
            continue
        key = (nq, span[0])
        if key in seen_quotes:
            rejected.append({**c, "reason": "duplicate of an accepted claim"})
            continue
        seen_quotes.add(key)
        relocated = sorted(set(c.get("sentence_ids") or [])) != span
        first = idx.by_id[span[0]]
        accepted.append(
            {
                "claim": c["claim"].strip(),
                "kind": c.get("kind", "claim"),
                "quote": quote,
                "sentence_ids": span,
                "start": first["start"],
                "support": support_score(c["claim"], quote),
                "relocated": relocated,
            }
        )
    return {"accepted": accepted, "rejected": rejected}


def coverage(transcript: dict, accepted: list[dict], nonclaims: list[dict]) -> dict:
    ids = [s["i"] for s in transcript["sentences"]]
    covered = {i for c in accepted for i in c["sentence_ids"]}
    filler = {n["i"] for n in nonclaims if n["i"] not in covered}
    missing = [i for i in ids if i not in covered and i not in filler]
    total = len(ids) or 1
    return {
        "sentences": len(ids),
        "covered_by_claims": len(covered),
        "marked_filler": len(filler),
        "unaccounted": len(missing),
        "unaccounted_ids": missing,
        "claim_coverage_pct": round(100 * len(covered) / total, 1),
        "accounted_pct": round(100 * (len(covered) + len(filler)) / total, 1),
    }
