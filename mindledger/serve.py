"""A small local web page with an ask box.

  python3 -m mindledger serve            # then open http://127.0.0.1:8765
  python3 -m mindledger serve --data data/<channel>   # another channel's folder

GET  /                 the page (mindledger/ask_page.html)
GET  /api/answers      questions already answered (data/answers/*.json), newest first
GET  /api/info         the channel's name + example questions from its own map/tree.json
POST /api/ask          {"question": "..."} -> the checked answer (same as `mindledger ask`)

Only listens on 127.0.0.1, so only this computer can use it. One question is worked on
at a time. A question asked before is read back from data/answers/ at no cost.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import ask as A
from .llm import BACKENDS, DEFAULT_MODEL, LLM, LLMError, UsageLimit, default_model_for, parse_fallback

PAGE = Path(__file__).with_name("ask_page.html")
_lock = threading.Lock()


def clean_question(raw) -> str | None:
    q = " ".join(str(raw or "").split())
    return q if 3 <= len(q) <= 500 else None


def list_answers(d: Path) -> list[dict]:
    out = []
    for p in (d / "answers").glob("*.json"):
        r = json.loads(p.read_text())
        if "quotes" in r:
            out.append({"question": r["question"], "found": len(r["quotes"]), "mtime": p.stat().st_mtime})
    out.sort(key=lambda x: -x["mtime"])
    return out


# The command each backend really runs, as the page's picture should name it.
AI_COMMAND = {"claude-cli": "claude -p", "codex-cli": "codex exec", "agy-cli": "agy -p",
              "custom-cli": "custom CLI", "anthropic": "Anthropic API"}


def channel_name(d: Path) -> str:
    st = d / "state.json"
    if st.exists():
        url = json.loads(st.read_text()).get("channel")
        return url.rstrip("/").split("/")[-1] if url else d.name
    # the first channel has no state.json: read the name from its map page's <title>
    for page in (d / "mindmap.html", d.parent / "out" / "mindmap.html" if d.name == A.D.name else None):
        if page and page.exists():
            with page.open(errors="ignore") as f:
                m = re.search(r"<title>Mindledger: ([^<]+)</title>", f.read(5000))
            if m:
                return m.group(1)
    return d.name


def page_info(d: Path, llm=None) -> dict:
    """The channel's name and example questions made from ITS OWN map (plain code, no AI).
    One example per subtheme; the page shows a random one each time it opens."""
    channel = channel_name(d)
    examples = []
    tree = d / "map" / "tree.json"
    if tree.exists():
        for th in json.loads(tree.read_text())["themes"]:
            examples += [f"What does he think about {s['name']}?" for s in th["subthemes"]]
    backend = getattr(llm, "backend", None)  # read now: a failover may have switched it
    return {"channel": channel, "examples": examples, "data": str(d),
            "ai": AI_COMMAND.get(backend, backend)}


def answer(llm: LLM, question: str, d: Path, ask_fn=A.ask) -> dict:
    """Saved answer if there is one (free); otherwise ask, check, save."""
    p = A.answer_path(question, d)
    if p.exists():
        r = json.loads(p.read_text())
        if "quotes" in r:  # answers saved before the page existed lack the page fields
            return {**r, "from_saved": True}
    with _lock:
        _, record = ask_fn(llm, question, d)
        A.save_answer(record, d)
    return {**record, "from_saved": False}


def make_handler(llm: LLM, d: Path, ask_fn=A.ask):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/answers":
                self._json(200, list_answers(d))
            elif self.path == "/api/info":
                self._json(200, page_info(d, llm))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/ask":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                q = clean_question(json.loads(self.rfile.read(min(n, 10000)) or b"{}").get("question"))
            except (ValueError, AttributeError):
                q = None
            if not q:
                return self._json(400, {"error": "Type a question of 3 to 500 characters."})
            try:
                self._json(200, answer(llm, q, d, ask_fn))
            except UsageLimit as e:
                self._json(429, {"error": f"Claude usage limit: {e}. Ask again after the reset."})
            except LLMError as e:
                self._json(502, {"error": f"Claude call failed: {e}"})
            except FileNotFoundError as e:
                self._json(404, {"error": f"{e.filename} does not exist: this folder has no claims yet. "
                                          "Process a channel first with `mindledger pilot`."})

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[serve] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mindledger serve")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backend", choices=list(BACKENDS), default="claude-cli")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback", default=None, help="comma-separated fallback CLI list")
    ap.add_argument("--cli-cmd", default=None, help="command template for custom-cli")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--data", type=Path, default=A.D, help="the channel's folder (default data/)")
    a = ap.parse_args(argv)
    d = a.data
    model = a.model or (None if a.backend == "auto" else default_model_for(a.backend))
    llm_kwargs = {}
    fb = parse_fallback(a.fallback)
    if fb:
        llm_kwargs["fallback"] = fb
    if a.cli_cmd:
        llm_kwargs["cli_cmd"] = a.cli_cmd
    llm = LLM(a.backend, model, A.CACHE, d / "costs.jsonl", a.effort, **llm_kwargs)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(llm, d))
    print(f"Mindledger ask page: http://127.0.0.1:{a.port}   answering from {d}/   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
