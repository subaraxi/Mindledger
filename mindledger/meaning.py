"""Warn when a claim line may say the OPPOSITE of the speaker's words. Plain code, no AI.

Two ways a found quote can still mislead:
1. The claim line drops or adds a "not":  quote "I don't like Rust", claim "I like Rust".
2. The quote was cut just after a "not":  speech "I do not think Rust is good", quote "think Rust is good".

It is a warning to go and read the quote, not a verdict. English only. It stays quiet when the
words before the quote explain the difference, and it misses reversals made without a "not" word (sarcasm, "good" for "bad", someone else's opinion).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .verify import STOPWORDS, _stem, normalize

NEGATORS = {"not", "never", "no", "cannot", "nobody", "nothing", "none", "neither", "nor", "without", "hardly", "barely",
            "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "cant", "couldnt", "wont", "wouldnt",
            "shouldnt", "havent", "hasnt", "hadnt", "aint", "mustnt", "neednt"}
# A "not" stops reaching at one of these, or after REACH words.
BREAKS = {"but", "because", "so", "if", "when", "unless", "and", "then", "cause", "while", "until", "though", "although", "which"}
REACH = 5
LED_UP = 12  # words before the quote that may explain a "not" in the claim
PRONOUNS = {"i", "you", "he", "she", "it", "we", "they", "that", "this", "there"}
ANSWERED = PRONOUNS | {"im", "were", "its", "youre", "hes", "shes", "theyre", "thats", "theres", "ive", "youve", "weve", "ill", "youll"}
# Words too common in speech to show what is being denied.
WEAK = {"know", "mean", "think", "really", "actually", "kind", "sort", "thing", "things", "something", "anything", "everything",
        "want", "going", "gonna", "even", "much", "lot", "say", "said", "speaker", "well", "right", "yeah", "one", "someone", "anyone",
        "way", "time", "people", "make", "makes", "need", "always", "ever", "anymore", "still", "maybe", "probably", "guess"}
# Small words between a "not" and what it denies: "not really good".
STEPPED_OVER = {"really", "actually", "even", "ever", "quite", "always", "kind", "sort", "much", "gonna", "going", "particularly"}
COMMON = {"like", "get", "have", "can"}
# "I do not think | Rust is good": the "not" still counts when one of these stands between it and the quote.
OPINION = {"think", "believe", "say", "saying", "agree", "feel", "thinking", "suggesting"}
# A quote starting with one of these begins a new thought, so a "not" before it belongs to the old one.
FRESH_START = ANSWERED | BREAKS | {"no", "yes", "yeah", "oh", "well", "like", "with", "in", "on", "at", "for", "to", "of", "from", "the", "a",
               "an", "my", "your", "his", "her", "our", "their", "some", "people", "what", "why", "how", "who", "where", "even", "just", "or", "all", "lets", "one", "never"}
# Words that already deny by themselves: "I don't like it" may fairly become "I hate it".
DENYING = re.compile(r"^(hat(e|es|ed)|dislik\w*|refus\w*|lack\w*|fail\w*|avoid\w*|impossib\w*|stop\w*|quit|bad|worse|worst|wrong|"
                     r"against|rather|instead|only|few|little|less|rare\w*|miss(es|ed|ing)?|doubt\w*|disagree\w*|reject\w*|den(y|ies|ied)|"
                     r"un(able|like|likely|happy|fair|sure|aware|known|clear|necessary|willing|used|important|safe|related|even)|"
                     r"useless|pointless|meaningless|worthless|absen\w*|zero|gave|difficult|hard|except|too)$")
PIECES = re.compile(r"[^\W_]+(?:'[^\W_]+)*|[.,;:?!]|--|—")


def _pieces(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("‘", "'")
    return [p.replace("'", "") if p[0].isalnum() else "|" for p in PIECES.findall(text)]


def _negates(ps: list[str], n: int, know: bool = False) -> bool:
    """Is piece n a real "not"? Leaves out "No, ..." as an answer and tags such as "isn't it?"."""
    w, after = ps[n], ps[n + 1] if n + 1 < len(ps) else "|"
    if w not in NEGATORS or after == "|" and w == "no":
        return False
    if w == "no" and (n == 0 or ps[n - 1] in {"oh", "say", "go", "no", "like", "|"}):  # "oh no, ..."
        return False
    if w == "no" and (after in ANSWERED or after in NEGATORS or after in {"matter", "doubt", "wonder", "one"}):
        return False
    if w.endswith("nt") and (after in PRONOUNS or after == "know" and not know):  # "isn't it", "I don't know, ..."
        return False
    return not (w == "not" and after in {"only", "just", "necessarily", "sure"})


def _polarity(ps: list[str], other: set[str], weak: bool = False, know: bool = False) -> dict[str, set[bool]]:
    """For each telling word: was it said under a "not" (True), without one (False), or both?
    weak=True also counts very common words ("I like it"). know=True takes "don't know" at its word
    instead of as a filler. other: the words of the other side. If the first word a "not" denies is
    missing there ("I haven't TOUCHED on jobs"), that "not" says nothing about the words after it."""
    out: dict[str, set[bool]] = {}
    left, first = 0, False
    for n, w in enumerate(ps):
        if _negates(ps, n, know):
            left, first = REACH, True
        elif w == "|" or w in BREAKS:
            left = 0
        else:
            if (w not in STOPWORDS or weak and w in COMMON) and (weak or w not in WEAK) and w not in NEGATORS and len(w) > 2:
                out.setdefault(_stem(w), set()).add(left > 0)
            left = max(left - 1, 0)
            if first and w not in STEPPED_OVER and (w not in STOPWORDS or w in COMMON):
                first = False
                left = left if _stem(w) in other else 0
    return out


def may_reverse(claim: str, quote: str, before: str = "") -> str | None:
    """A short reason if the claim may say the opposite of the speaker, else None.
    `before`: what the speaker said just before the quote starts."""
    cp, qp, bp = _pieces(claim), _pieces(quote), _pieces(before)
    claim_not = any(w in NEGATORS for w in cp)
    quote_not = any(w in NEGATORS for w in qp)
    if claim_not and quote_not:
        return None  # both deny something; plain code cannot tell whether it is the same thing
    if claim_not or quote_not:
        if _rhetorical(quote, before) or re.search(r"\bask(s|ed|ing)?\b", claim.lower()):
            return None
        know = "know" in cp and "know" in qp
        c_words, q_words = {_stem(w) for w in cp}, {_stem(w) for w in qp}
        for weak in (False, True):
            claimed, said = _polarity(cp, q_words, weak, know), _polarity(qp, c_words, weak, know)
            if any(w in said and not claimed[w] & said[w] for w in claimed):
                break
        else:
            return None
        if claim_not:
            if _denies(qp, cp) or any(w in NEGATORS for w in bp):
                return None
            return 'the claim says "not", the quote does not'
        return None if _denies(cp, qp) else 'the quote says "not", the claim does not'
    # Neither has a "not": was the quote cut off right after one?
    direct = bp and qp and _hard_not(bp[-1]) and qp[0] not in FRESH_START
    opinion = len(bp) > 1 and bp[-1] in OPINION and _hard_not(bp[-2])
    if (direct or opinion) and not _denies(cp, qp):
        return 'the speaker said "not" just before this quote starts'
    return None


def _rhetorical(quote: str, before: str) -> bool:
    """"It's not like you have to pay" means you do; "why should that cost anything?" means it should not."""
    q = quote.lower().replace("’", "'")
    if re.search(r"\bnot like\b", before.lower()[-40:] + " " + q):
        return True
    if re.search(r"\byou (really )?think\b|\bwho said\b|\bmean to tell me\b", q):
        return True
    return bool(re.search(r"\b(why|how|who|what)\s+(the \w+ )?(should|would|could|can|do|does|did|is|are|dare|many people)\b", q)) or (
        "?" in q and bool(re.search(r"(^|[.,?!]\s*|\blike,? )(do|does|did|is|are|can|could|would|should)\s+\w+", q)))


def _denies(ps: list[str], other: list[str]) -> bool:
    """Has it a denying word the other side lacks, which may stand in for the missing "not"?"""
    return any(DENYING.match(w) and w not in other for w in ps)


def _hard_not(w: str) -> bool:
    return w in {"not", "never", "cannot"} or w in NEGATORS and w.endswith("nt")


def said_before(sentence: str, quote: str) -> str:
    """The part of the sentence in front of the quote; "" if the quote starts the sentence."""
    words, q = sentence.split(), normalize(quote)
    for n in range(len(words)):
        rest = normalize(" ".join(words[n:]))
        if rest and (rest + " ").startswith(q + " ") or rest and (q + " ").startswith(rest + " "):
            return " ".join(words[:n])
    return ""


def claim_warning(c: dict, by_id: dict[int, dict]) -> str | None:
    """may_reverse for a ledger claim; by_id: its transcript's sentences by number."""
    warning = may_reverse(c["claim"], c["quote"])
    ids = c.get("sentence_ids") or [None]
    first, previous = by_id.get(ids[0]), by_id.get(ids[0] - 1) if ids[0] is not None else None
    if first is None:
        return warning
    here = said_before(first["text"], c["quote"]) if any(w in NEGATORS for w in _pieces(first["text"])) or warning else ""
    if not warning:
        return may_reverse(c["claim"], c["quote"], here)
    # A warning must survive the words that led up to the quote. Speech is often cut mid-sentence.
    led_up = ((previous["text"] if previous else "") + " " + here).split()[-LED_UP:]
    return may_reverse(c["claim"], c["quote"], " ".join(led_up))


def all_warnings(claims: list[dict], d: Path) -> dict[str, str]:
    """{claim id: reason} for a channel's claims. Only reads; nothing is stored in the ledger."""
    out, sentences = {}, {}
    for c in claims:
        v = c["video_id"]
        if v not in sentences:
            p = Path(d) / "transcripts" / f"{v}.json"
            sentences[v] = {s.get("i", n): s for n, s in enumerate(json.loads(p.read_text())["sentences"])} if p.exists() else {}
        reason = claim_warning(c, sentences[v])
        if reason:
            out[c["id"]] = reason
    return out
