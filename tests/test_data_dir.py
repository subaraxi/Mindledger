"""One data folder per channel (--data): a second channel must not overwrite or mix with the first.

Runs `pilot`, `ask` and `serve` with the network, Whisper and the AI faked, in a temporary working folder.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import ask as A
from mindledger import serve as S

VIDEOS = [{"id": "vid1", "duration": 60, "title": "One"}]


def fake_transcript(raw, vid):
    return {"video_id": vid, "title": "One", "upload_date": "20260101", "duration": 60,
            "subtitle_kind": "fake", "sentences": [{"text": "The sky is green.", "start": 0.0}]}


def fake_extract(llm, t, workers=4):
    return {"video_id": t["video_id"], "title": t["title"], "upload_date": t["upload_date"],
            "claims": [{"id": "vid1-1", "video_id": "vid1", "claim": "sky green", "quote": "The sky is green.", "start": 0.0}],
            "rejected": [], "coverage": {"claim_coverage_pct": 100, "marked_filler": 0, "unaccounted": 0, "sentences": 1}}


class TestPilotDataFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        self.llm_args = []

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def run_pilot(self, *extra):
        def fake_llm(*a, **k):
            self.llm_args.append(a)
            return None
        with mock.patch.object(M, "list_channel", return_value=VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=fake_extract), \
             mock.patch.object(M, "organize", return_value={"themes": [], "unplaced": 0}), \
             mock.patch.object(M, "render", return_value="<html>page</html>"), \
             mock.patch.object(M, "LLM", side_effect=fake_llm):
            return M.main(["pilot", "--channel", "https://www.youtube.com/@x", "--all", "--source", "captions", *extra])

    def test_data_option_writes_everything_inside_that_folder(self):
        self.assertEqual(self.run_pilot("--data", "data/second"), 0)
        d = Path("data/second")
        for f in ["selection.json", "ledger/claims.jsonl", "map/tree.json", "claims/vid1.json",
                  "transcripts/vid1.json", "mindmap.html"]:
            self.assertTrue((d / f).exists(), f)
        # nothing of the first channel's places is touched
        self.assertFalse(Path("out").exists())
        self.assertEqual(sorted(p.name for p in Path("data").iterdir()), ["second"])
        # model answers stay in the one shared cache; costs per channel
        self.assertEqual(self.llm_args[0][2], Path("data/cache"))
        self.assertEqual(self.llm_args[0][3], d / "costs.jsonl")

    def test_default_is_unchanged_for_the_first_channel(self):
        self.assertEqual(self.run_pilot(), 0)
        self.assertTrue(Path("out/mindmap.html").exists())
        self.assertTrue(Path("data/ledger/claims.jsonl").exists())
        self.assertTrue(Path("data/map/tree.json").exists())

    def test_page_path(self):
        self.assertEqual(M.page_path(Path("data")), Path("out/mindmap.html"))
        self.assertEqual(M.page_path(Path("data/b")), Path("data/b/mindmap.html"))


class TestAskAndServeDataFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def test_ask_reads_and_saves_in_the_data_folder(self):
        seen = {}

        def fake_ask(llm, q, d=A.D):
            seen["d"] = d
            return "text", {"question": q}
        with mock.patch.object(A, "ask", side_effect=fake_ask), mock.patch.object(A, "LLM") as llm:
            self.assertEqual(A.main(["what?", "--data", "data/second"]), 0)
        self.assertEqual(seen["d"], Path("data/second"))
        self.assertEqual(len(list(Path("data/second/answers").glob("*.json"))), 1)
        self.assertFalse(Path("data/answers").exists())
        self.assertEqual(llm.call_args[0][2], Path("data/cache"))

    def test_coverage_counts_only_that_folder(self):
        for name, n in [("data", 5), ("data/second", 2)]:
            d = Path(name)
            (d / "ledger").mkdir(parents=True)
            (d / "map").mkdir()
            (d / "claims").mkdir()
            (d / "ledger" / "claims.jsonl").write_text(json.dumps({"id": f"{name}-1"}) + "\n")
            (d / "map" / "tree.json").write_text(json.dumps({"themes": []}))
            (d / "claims" / "v.json").write_text(json.dumps({"coverage": {"sentences": n, "marked_filler": 0, "unaccounted": 0}}))
        _, _, outside = A.load(Path("data/second"))
        self.assertEqual((outside["videos"], outside["sentences"]), (1, 2))

    def test_serve_uses_the_data_folder(self):
        got = {}

        class FakeServer:
            def __init__(self, addr, handler):
                got["handler"] = handler

            def serve_forever(self):
                raise KeyboardInterrupt

        def fake_handler(llm, d, ask_fn=None):
            got["d"] = d
            return object
        with mock.patch.object(S, "ThreadingHTTPServer", FakeServer), \
             mock.patch.object(S, "make_handler", side_effect=fake_handler), mock.patch.object(S, "LLM"):
            self.assertEqual(S.main(["--data", "data/second", "--port", "0"]), 0)
        self.assertEqual(got["d"], Path("data/second"))


if __name__ == "__main__":
    unittest.main()
