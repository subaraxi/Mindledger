"""Render the ledger as one self-contained HTML page: no server, no CDN, opens offline."""

from __future__ import annotations

import html
import json
from collections import Counter

from .transcript import seconds_to_clock

E = html.escape

PIPELINE_SVG = """
<svg viewBox="0 0 1000 250" role="img" aria-label="How this map was made">
 <defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#888"/></marker></defs>
 <g font-size="13" text-anchor="middle">
  <rect x="10" y="20" width="170" height="70" rx="8" class="code"/><text x="95" y="48" font-weight="600">python3 tools/yt-dlp</text><text x="95" y="70">data/raw/&lt;id&gt;.en.vtt</text>
  <rect x="210" y="20" width="170" height="70" rx="8" class="code"/><text x="295" y="48" font-weight="600">transcript.py</text><text x="295" y="70">data/transcripts/&lt;id&gt;.json</text>
  <rect x="410" y="20" width="170" height="70" rx="8" class="ai"/><text x="495" y="48" font-weight="600">claude -p (extract.py)</text><text x="495" y="70">proposes claim + quote</text>
  <rect x="610" y="20" width="170" height="70" rx="8" class="code"/><text x="695" y="48" font-weight="600">verify.py</text><text x="695" y="70">quote in transcript?</text>
  <rect x="810" y="20" width="180" height="70" rx="8" class="code"/><text x="900" y="48" font-weight="600">data/ledger/claims.jsonl</text><text x="900" y="70">only if quote is found</text>
  <rect x="610" y="150" width="170" height="70" rx="8" class="ai"/><text x="695" y="178" font-weight="600">claude -p (organize.py)</text><text x="695" y="200">names the branches</text>
  <rect x="810" y="150" width="180" height="70" rx="8" class="code"/><text x="900" y="178" font-weight="600">out/mindmap.html</text><text x="900" y="200">this page</text>
  <rect x="410" y="150" width="170" height="70" rx="8" class="code"/><text x="495" y="178" font-weight="600">rejected / missed</text><text x="495" y="200">sent back for pass 2</text>
 </g>
 <g stroke="#888" stroke-width="1.5" fill="none" marker-end="url(#a)">
  <path d="M180 55H208"/><path d="M380 55H408"/><path d="M580 55H608"/><path d="M780 55H808"/>
  <path d="M900 90V120H695V148"/><path d="M780 185H808"/><path d="M640 90V130H495V148"/><path d="M450 150V92"/>
 </g>
 <g font-size="12"><rect x="12" y="160" width="14" height="14" class="code"/><text x="32" y="172">plain code: decides</text>
 <rect x="12" y="185" width="14" height="14" class="ai"/><text x="32" y="197">AI: only proposes</text></g>
</svg>"""

CSS = """
:root{--bg:#fbfaf7;--fg:#1f1e1c;--mut:#6b6a65;--line:#e3e0d8;--acc:#534ab7;--ai:#eeedfe;--code:#e1f5ee;--warn:#faeeda}
@media(prefers-color-scheme:dark){:root{--bg:#1b1b19;--fg:#ecebe6;--mut:#a3a19a;--line:#35342f;--acc:#afa9ec;--ai:#2c2a4a;--code:#11352b;--warn:#3d2c0c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 20px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 10px}
.mut{color:var(--mut)}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}
.stat{border:1px solid var(--line);border-radius:10px;padding:10px 12px}.stat b{display:block;font-size:22px}
svg{width:100%;height:auto;margin:8px 0}svg text{fill:var(--fg)}svg .ai{fill:var(--ai);stroke:var(--acc)}svg .code{fill:var(--code);stroke:#1d9e75}
input{width:100%;padding:10px 12px;font-size:15px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--fg)}
details{border-left:2px solid var(--line);margin:4px 0 4px 6px;padding-left:12px}summary{cursor:pointer;padding:3px 0}
.theme>summary{font-size:18px;font-weight:600}.sub>summary{font-weight:600}.cnt{color:var(--mut);font-weight:400;font-size:13px}
.claim{margin:6px 0 10px;padding:8px 10px;border:1px solid var(--line);border-radius:8px}
.q{font-family:Georgia,serif;font-style:italic;color:var(--mut);margin-top:3px}a{color:var(--acc)}
.tag{font-size:11px;padding:1px 6px;border-radius:9px;background:var(--line);margin-left:6px}.warn{background:var(--warn)}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid var(--line);padding:6px;text-align:left}
.hide{display:none}
"""

JS = """
const box=document.getElementById('q');
box.addEventListener('input',()=>{const q=box.value.toLowerCase().trim();
 document.querySelectorAll('.claim').forEach(c=>c.classList.toggle('hide',q&&!c.textContent.toLowerCase().includes(q)));
 document.querySelectorAll('#map details').forEach(d=>{const vis=d.querySelectorAll('.claim:not(.hide)').length;
  d.classList.toggle('hide',q&&!vis);if(q)d.open=vis>0;});});
document.getElementById('expand').onclick=()=>document.querySelectorAll('#map details').forEach(d=>d.open=true);
document.getElementById('collapse').onclick=()=>document.querySelectorAll('#map details').forEach(d=>d.open=false);
"""


def _claim_html(c: dict, videos: dict, warning: str | None = None) -> str:
    v = videos[c["video_id"]]
    t = int(c["start"])
    flags = ""
    if c["support"] < 0.5:
        flags += '<span class="tag warn" title="The claim line uses many words not in the quote. Check it against the quote.">check wording</span>'
    if warning:
        flags += f'<span class="tag warn">may be reversed: {E(warning)}</span>'
    return (
        f'<div class="claim"><div>{E(c["claim"])}<span class="tag">{E(c["kind"])}</span>{flags}</div>'
        f'<div class="q">&ldquo;{E(c["quote"])}&rdquo;</div>'
        f'<div class="mut" style="font-size:13px"><a href="{E(v["url"])}&t={t}s" target="_blank" rel="noopener">'
        f'&#9654; {seconds_to_clock(t)}</a> &middot; {E(v["title"])} &middot; {E(_date(v["upload_date"]))}</div></div>'
    )


def _date(d):
    return f"{d[:4]}-{d[4:6]}-{d[6:]}" if d and len(d) == 8 else (d or "")


def render(tree: dict, claims: list[dict], per_video: list[dict], costs: list[dict], channel: str,
           warnings: dict[str, str] | None = None) -> str:
    warnings = warnings or {}
    by_id = {c["id"]: c for c in claims}
    videos = {v["video_id"]: v for v in per_video}
    sentences = sum(v["coverage"]["sentences"] for v in per_video)
    covered = sum(v["coverage"]["covered_by_claims"] for v in per_video)
    filler = sum(v["coverage"]["marked_filler"] for v in per_video)
    gaps = sum(v["coverage"]["unaccounted"] for v in per_video)
    rejected = sum(len(v["rejected"]) for v in per_video)
    hours = sum((v.get("duration") or 0) for v in per_video) / 3600
    cost = sum((c.get("cost_usd") or 0) for c in costs)
    flagged = sum(1 for c in claims if c["support"] < 0.5)
    pct = lambda a: f"{100 * a / max(sentences, 1):.1f}%"

    parts = []
    for th in tree["themes"]:
        n_th = sum(len(g["ids"]) for s in th["subthemes"] for g in s["groups"])
        parts.append(f'<details class="theme"><summary>{E(th["name"])} <span class="cnt">{n_th}</span></summary>')
        for st in th["subthemes"]:
            n_st = sum(len(g["ids"]) for g in st["groups"])
            parts.append(f'<details class="sub"><summary>{E(st["name"])} <span class="cnt">{n_st}</span></summary>')
            for g in st["groups"]:
                cs = [by_id[i] for i in g["ids"] if i in by_id]
                nv = len({c["video_id"] for c in cs})
                said = f" &middot; said in {nv} videos" if nv > 1 else ""
                parts.append(f'<details><summary>{E(g["label"])} <span class="cnt">{len(cs)}{said}</span></summary>')
                parts += [_claim_html(c, videos, warnings.get(c["id"])) for c in sorted(cs, key=lambda c: (videos[c["video_id"]]["upload_date"] or "", c["start"]))]
                parts.append("</details>")
            parts.append("</details>")
        parts.append("</details>")

    rows = []
    for v in sorted(per_video, key=lambda v: v["upload_date"] or ""):
        cv = v["coverage"]
        rej = Counter(r["reason"] for r in v["rejected"])
        rows.append(
            f'<tr><td><a href="{E(v["url"])}" target="_blank" rel="noopener">{E(v["title"])}</a><br><span class="mut">{_date(v["upload_date"])} &middot; {E(v.get("subtitle_kind", ""))} subtitles</span></td>'
            f'<td>{cv["sentences"]}</td><td>{len(v["claims"])}</td><td>{cv["claim_coverage_pct"]}%</td><td>{cv["marked_filler"]}</td>'
            f'<td>{cv["unaccounted"]}</td><td>{len(v["rejected"])}<br><span class="mut" style="font-size:12px">{E("; ".join(f"{k}: {n}" for k, n in rej.items()))}</span></td></tr>'
        )

    kinds = Counter(c["kind"] for c in claims)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mindledger: {E(channel)}</title><style>{CSS}</style></head><body><main>
<h1>Mindledger: {E(channel)}</h1>
<div class="mut">Every card is one idea the speaker said, with his exact words and a link to the second he said it. The one-line claim and the branch names are the AI's words. Code checked that each quote is in the transcript. The meaning of the claim line is not checked, so trust the quote. Cards marked &ldquo;may be reversed&rdquo; have a &ldquo;not&rdquo; on one side only: read those quotes first. Most turn out fine, and some reversals are missed.</div>
<div class="stats">
<div class="stat"><b>{len(per_video)}</b>videos &middot; {hours:.1f} h</div>
<div class="stat"><b>{len(claims)}</b>claims, each quote found word for word</div>
<div class="stat"><b>{pct(covered)}</b>of {sentences} spoken sentences inside a claim</div>
<div class="stat"><b>{filler}</b>sentences marked filler ({pct(filler)})</div>
<div class="stat"><b>{gaps}</b>sentences unaccounted ({pct(gaps)})</div>
<div class="stat"><b>{rejected}</b>AI proposals rejected by code</div>
<div class="stat"><b>{flagged}</b>claims flagged &ldquo;check wording&rdquo;</div>
<div class="stat"><b>{sum(1 for c in claims if c["id"] in warnings)}</b>claims flagged &ldquo;may be reversed&rdquo; (type that in the search box to list them)</div>
<div class="stat"><b>${cost:.2f}</b>model cost (list price)</div>
</div>
<h2>How this map was made</h2>{PIPELINE_SVG}
<p class="mut">Commands: <code>python3 -m mindledger pilot --channel {E(channel)} --n {len(per_video)}</code>. The AI proposes claims; <code>verify.py</code> keeps a claim only if its quote is found word for word in the transcript. Sentences no claim covers go back for a second pass; whatever is left is counted above, not hidden.</p>
<h2>Mind map</h2>
<input id="q" placeholder="Search claims and quotes, e.g. money, purpose, friends">
<p><button id="expand">Open all</button> <button id="collapse">Close all</button> <span class="mut">Kinds: {E(", ".join(f"{k} {n}" for k, n in kinds.most_common()))}</span></p>
<div id="map">{"".join(parts)}</div>
<h2>Audit, per video</h2>
<table><tr><th>Video</th><th>Sentences</th><th>Claims</th><th>Covered</th><th>Filler</th><th>Unaccounted</th><th>Rejected</th></tr>{"".join(rows)}</table>
<p class="mut">Built by Mindledger. Ledger: <code>data/ledger/claims.jsonl</code>. Per-video detail, rejected proposals and filler reasons: <code>data/claims/&lt;id&gt;.json</code>.</p>
</main><script>{JS}</script></body></html>"""
