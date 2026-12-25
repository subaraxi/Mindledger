"""Group the ledger's claims into a mind map. The model names branches; code checks placement.

Built to scale to a whole channel (10,000+ claims) in three steps:
  A. skeleton : themes and subthemes drafted from an even sample of claims
  B. assign   : every claim sent, in batches, to one subtheme (small answers, easy to check)
  C. group    : inside each subtheme, claims stating the same idea are grouped

Check after every step: each claim id is placed exactly once. Unknown ids are dropped,
repeats keep their first place, anything left out is asked again, and whatever still
remains is parked under "Not yet placed" so nothing silently disappears.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .llm import LLM

SAMPLE = 1200       # claims shown when drafting the skeleton
ASSIGN_BATCH = 250  # claims per assignment call
GROUP_BATCH = 250   # claims per grouping call

RULES = """Names are short neutral labels (2-6 words), taken from the speaker's own vocabulary where possible.
Labels describe topics; they never judge, summarise an argument, or add ideas."""

SKELETON_SYSTEM = f"""You design the outline of a mind map of everything one speaker has said.
You see an even sample of his claims. Propose 6-14 themes, each with 3-10 subthemes, that together
can hold every claim, including stories about his own life and remarks about his channel.
Give each subtheme a one-line scope note so another reader can place claims into it.
{RULES}"""

ASSIGN_SYSTEM = """You place claims into a fixed mind-map outline. For each claim id, choose the one
subtheme code that fits best. Use only codes from the outline. Place every claim id once."""

GROUP_SYSTEM = f"""You group claims inside one subtheme of a mind map. A group holds claims that state
the same idea, often from different videos; a claim that stands alone is its own group.
Place every claim id exactly once. Do not invent ids.
{RULES}"""


def _obj(props: dict, req=None) -> dict:
    return {"type": "object", "properties": props, "required": req or list(props), "additionalProperties": False}


S = {"type": "string"}
SKELETON_SCHEMA = _obj({"themes": {"type": "array", "items": _obj({
    "name": S, "subthemes": {"type": "array", "items": _obj({"name": S, "scope": S})}})}})
ASSIGN_SCHEMA = _obj({"placements": {"type": "array", "items": _obj({"id": S, "code": S})}})
GROUP_SCHEMA = _obj({"groups": {"type": "array", "items": _obj({"label": S, "ids": {"type": "array", "items": S}})}})


def _even_sample(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(k * step)] for k in range(n)]


def _assign(llm: LLM, outline: str, codes: set[str], batch: list[tuple[str, str]], label: str) -> dict[str, str]:
    listing = "\n".join(f"{k} | {txt}" for k, txt in batch)
    ans = llm.ask_json(ASSIGN_SYSTEM, f"OUTLINE (code: theme > subtheme - scope):\n{outline}\n\nCLAIMS (id | claim):\n{listing}\n",
                       ASSIGN_SCHEMA, label=label)
    want = {k for k, _ in batch}
    out: dict[str, str] = {}
    for p in ans["placements"]:
        if p["id"] in want and p["code"] in codes and p["id"] not in out:
            out[p["id"]] = p["code"]
    return out


def _group(llm: LLM, path: str, batch: list[tuple[str, str]], label: str) -> list[dict]:
    listing = "\n".join(f"{k} | {txt}" for k, txt in batch)
    ans = llm.ask_json(GROUP_SYSTEM, f"SUBTHEME: {path}\n\nCLAIMS (id | claim):\n{listing}\n", GROUP_SCHEMA, label=label)
    want, seen, groups = {k for k, _ in batch}, set(), []
    for g in ans["groups"]:
        ids = [i for i in g["ids"] if i in want and not (i in seen or seen.add(i))]
        if ids:
            groups.append({"label": g["label"], "ids": ids})
    # anything the model forgot stays visible as its own group
    groups += [{"label": txt[:60], "ids": [k]} for k, txt in batch if k not in seen]
    return groups


def organize(llm: LLM, claims: list[dict], workers: int = 4) -> dict:
    sid = {f"c{n}": c for n, c in enumerate(claims)}
    items = [(k, c["claim"]) for k, c in sid.items()]

    # A. skeleton
    sample = "\n".join(f"- {txt}" for _, txt in _even_sample(items, SAMPLE))
    sk = llm.ask_json(SKELETON_SYSTEM, f"{len(items)} claims in total. SAMPLE:\n{sample}\n", SKELETON_SCHEMA, label="organize:skeleton")
    subs: dict[str, tuple[str, str]] = {}
    lines = []
    for ti, th in enumerate(sk["themes"]):
        for si, st in enumerate(th["subthemes"]):
            code = f"T{ti + 1}.{si + 1}"
            subs[code] = (th["name"], st["name"])
            lines.append(f"{code}: {th['name']} > {st['name']} - {st['scope']}")
    outline = "\n".join(lines)

    # B. assign, then re-ask once for anything missed
    placed: dict[str, str] = {}
    for rnd in range(2):
        todo = [it for it in items if it[0] not in placed]
        if not todo:
            break
        batches = [todo[i : i + ASSIGN_BATCH] for i in range(0, len(todo), ASSIGN_BATCH)]
        with ThreadPoolExecutor(workers) as pool:
            for got in pool.map(lambda a: _assign(llm, outline, set(subs), a[1], f"organize:assign:{rnd}:{a[0]}"), enumerate(batches)):
                placed.update(got)
    unplaced = [k for k, _ in items if k not in placed]

    # C. group inside each subtheme
    by_sub: dict[str, list[tuple[str, str]]] = {}
    for k, txt in items:
        if k in placed:
            by_sub.setdefault(placed[k], []).append((k, txt))
    jobs = [(code, n, members[i : i + GROUP_BATCH]) for code, members in by_sub.items()
            for n, i in enumerate(range(0, len(members), GROUP_BATCH))]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(
            lambda j: (j[0], _group(llm, " > ".join(subs[j[0]]), j[2], f"organize:group:{j[0]}:{j[1]}")), jobs))

    tree: dict = {"themes": []}
    themes: dict[str, dict] = {}
    for code in subs:  # keep skeleton order
        th_name, st_name = subs[code]
        groups = [g for c, gs in results if c == code for g in gs]
        if not groups:
            continue
        th = themes.setdefault(th_name, {"name": th_name, "subthemes": []})
        if th not in tree["themes"]:
            tree["themes"].append(th)
        th["subthemes"].append({"name": st_name, "groups": groups})
    if unplaced:
        tree["themes"].append({"name": "Not yet placed", "subthemes": [
            {"name": "Waiting for the next run", "groups": [{"label": "Unplaced", "ids": unplaced}]}]})

    # final check, then swap short ids for the ledger's permanent ids
    all_ids = [i for t in tree["themes"] for s in t["subthemes"] for g in s["groups"] for i in g["ids"]]
    assert sorted(all_ids) == sorted(sid), "organize: a claim was lost or duplicated"
    for t in tree["themes"]:
        for s in t["subthemes"]:
            for g in s["groups"]:
                g["ids"] = [sid[i]["id"] for i in g["ids"]]
    tree["unplaced"] = len(unplaced)
    return tree
