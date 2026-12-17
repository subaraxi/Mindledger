"""The local ask page's server, over real HTTP on a free port, with a fake ask (no AI calls)."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from mindledger import serve
from mindledger.llm import UsageLimit


class FakeAsk:
    def __init__(self, exc=None):
        self.calls, self.exc = [], exc

    def __call__(self, llm, question, d):
        self.calls.append(question)
        if self.exc:
            raise self.exc
        return "text", {"question": question, "quotes": [{"n": 1}], "lines": [], "dropped": [], "dropped_summary": []}


class TestServe(unittest.TestCase):
    def start(self, fake):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(None, self.d, fake))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        if not hasattr(self, "srv"):
            return
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def post(self, body: bytes):
        req = urllib.request.Request(self.base + "/api/ask", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_page_is_served_and_has_the_picture_and_the_box(self):
        self.start(FakeAsk())
        with urllib.request.urlopen(self.base + "/") as r:
            html = r.read().decode()
        self.assertIn('aria-label="How a question is answered"', html)
        self.assertIn("data/transcripts/&lt;id&gt;.json", html)
        self.assertIn('<input id="q"', html)

    def test_ask_once_then_saved_answer_is_free(self):
        fake = FakeAsk()
        self.start(fake)
        code, a = self.post(json.dumps({"question": "  Why   money? "}).encode())
        self.assertEqual((code, a["question"], a["from_saved"]), (200, "Why money?", False))
        code, b = self.post(json.dumps({"question": "Why money?"}).encode())
        self.assertEqual((code, b["from_saved"]), (200, True))
        self.assertEqual(fake.calls, ["Why money?"])
        with urllib.request.urlopen(self.base + "/api/answers") as r:
            self.assertEqual([x["question"] for x in json.loads(r.read())], ["Why money?"])

    def test_bad_input_is_refused_without_asking(self):
        fake = FakeAsk()
        self.start(fake)
        self.assertEqual(self.post(b'{"question": "hi"}')[0], 400)
        self.assertEqual(self.post(b"not json")[0], 400)
        self.assertEqual(self.post(json.dumps({"question": "x" * 501}).encode())[0], 400)
        self.assertEqual(fake.calls, [])

    def test_usage_limit_is_a_clear_429(self):
        self.start(FakeAsk(UsageLimit("resets 5:20am (UTC)")))
        code, j = self.post(b'{"question": "Why money?"}')
        self.assertEqual(code, 429)
        self.assertIn("resets 5:20am (UTC)", j["error"])

    def test_only_listens_on_this_computer(self):
        src = Path(serve.__file__).read_text()
        self.assertIn('ThreadingHTTPServer(("127.0.0.1", a.port)', src)


    def test_example_questions_come_from_this_channels_map(self):
        self.start(FakeAsk())
        (self.d / "map").mkdir()
        (self.d / "map" / "tree.json").write_text(json.dumps({"themes": [
            {"name": "Programming Languages", "subthemes": [{"name": "Rust", "groups": []}, {"name": "Jai", "groups": []}]},
            {"name": "Tools", "subthemes": [{"name": "Debugging and Errors", "groups": []}]}]}))
        (self.d / "state.json").write_text(json.dumps({"channel": "https://www.youtube.com/@absolute_bajoding"}))
        with urllib.request.urlopen(self.base + "/api/info") as r:
            info = json.loads(r.read())
        self.assertEqual(info["channel"], "@absolute_bajoding")
        self.assertEqual(info["examples"], ["What does he think about Rust?", "What does he think about Jai?",
                                            "What does he think about Debugging and Errors?"])

    def test_info_without_a_map_has_no_examples(self):
        self.start(FakeAsk())
        with urllib.request.urlopen(self.base + "/api/info") as r:
            info = json.loads(r.read())
        self.assertEqual(info["examples"], [])

    def test_channel_name_from_map_page_when_no_state_file(self):
        self.start(FakeAsk())
        (self.d / "mindmap.html").write_text("<html><head><title>Mindledger: @uncagedeagle</title></head></html>")
        with urllib.request.urlopen(self.base + "/api/info") as r:
            info = json.loads(r.read())
        self.assertEqual(info["channel"], "@uncagedeagle")

    def test_info_names_the_real_ai_command_and_data_folder(self):
        class FakeLLM:
            backend = "codex-cli"
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name) / "chan"
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(FakeLLM(), self.d, FakeAsk()))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        with urllib.request.urlopen(self.base + "/api/info") as r:
            info = json.loads(r.read())
        self.assertEqual(info["ai"], "codex exec")
        self.assertEqual(info["data"], str(self.d))
        FakeLLM.backend = "claude-cli"  # after a failover the page shows the backend now in use
        with urllib.request.urlopen(self.base + "/api/info") as r:
            self.assertEqual(json.loads(r.read())["ai"], "claude -p")

    def test_page_fills_in_ai_name_and_folder(self):
        self.start(FakeAsk())
        with urllib.request.urlopen(self.base + "/") as r:
            html = r.read().decode()
        self.assertIn('id="ai1"', html)
        self.assertIn('id="ai2"', html)
        self.assertNotIn("2 Claude calls", html)

    def test_page_has_no_fixed_example_from_one_channel(self):
        self.start(FakeAsk())
        with urllib.request.urlopen(self.base + "/") as r:
            html = r.read().decode()
        self.assertNotIn("psychiatrists", html)
        self.assertIn('fetch("/api/info")', html)


if __name__ == "__main__":
    unittest.main()
