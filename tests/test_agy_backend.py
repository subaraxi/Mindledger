"""Tests for the agy-cli backend, CLI wiring (--backend/--model), and pilot claim reuse."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import ask as A
from mindledger import llm as L
from mindledger import serve as S

VIDEOS = [{"id": "vid1", "duration": 60, "title": "One"}]


def fake_transcript(raw, vid):
    return {
        "video_id": vid,
        "title": "One",
        "upload_date": "20260101",
        "duration": 60,
        "subtitle_kind": "fake",
        "sentences": [{"i": 0, "text": "The sky is green.", "start": 0.0}],
    }


def fake_extract(llm, t, workers=4):
    return {
        "video_id": t["video_id"],
        "title": t["title"],
        "upload_date": t["upload_date"],
        "url": f"https://www.youtube.com/watch?v={t['video_id']}",
        "claims": [
            {
                "id": f"{t['video_id']}#0000",
                "video_id": t["video_id"],
                "claim": "fresh claim",
                "quote": "The sky is green.",
                "start": 0.0,
            }
        ],
        "rejected": [],
        "filler": [],
        "coverage": {
            "claim_coverage_pct": 100.0,
            "marked_filler": 0,
            "unaccounted": 0,
            "sentences": len(t["sentences"]),
        },
        "passes": [],
    }


class TestAgyBackend(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name) / "cache"
        self.cost_log = Path(self.tmp.name) / "costs.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_agy_default_model_and_override(self):
        llm_default = L.LLM(backend="agy-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        self.assertEqual(llm_default.model, "claude-opus-5-5-high")

        llm_custom = L.LLM(
            backend="agy-cli",
            model="claude-sonnet-5-5-high",
            cache_dir=self.cache_dir,
            cost_log=self.cost_log,
        )
        self.assertEqual(llm_custom.model, "claude-sonnet-5-5-high")

        llm_claude = L.LLM(backend="claude-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        self.assertEqual(llm_claude.model, "claude-opus-5-5")

    def test_agy_cli_invokes_expected_flags_caches_and_logs(self):
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        payload = {
            "conversation_id": "conv-1",
            "status": "SUCCESS",
            "response": '{"ok":true}\n',
            "structured_output": {"ok": True},
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        }
        proc = subprocess.CompletedProcess(args=["agy"], returncode=0, stdout=json.dumps(payload), stderr="")

        llm = L.LLM(backend="agy-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        with mock.patch.object(L.subprocess, "run", return_value=proc) as run_mock:
            out1 = llm.ask_json("Be strict.", "Return ok=true.", schema, label="test:one")
            out2 = llm.ask_json("Be strict.", "Return ok=true.", schema, label="test:one")

        self.assertEqual(out1, {"ok": True})
        self.assertEqual(out2, {"ok": True})
        self.assertEqual(run_mock.call_count, 1)

        cmd = run_mock.call_args[0][0]
        self.assertTrue(cmd[0].endswith("agy"))
        self.assertIn("--output-format", cmd)
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertIn("--json-schema", cmd)
        self.assertEqual(json.loads(cmd[cmd.index("--json-schema") + 1]), schema)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--model", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "claude-opus-5-5-high")
        self.assertIn("-p", cmd)
        prompt_arg = cmd[cmd.index("-p") + 1]
        self.assertIn("Be strict.", prompt_arg)
        self.assertIn("Return ok=true.", prompt_arg)

        log_rows = [json.loads(line) for line in self.cost_log.read_text().splitlines()]
        self.assertEqual(len(log_rows), 1)
        self.assertEqual(log_rows[0]["backend"], "agy-cli")
        self.assertEqual(log_rows[0]["model"], "claude-opus-5-5-high")
        self.assertEqual(log_rows[0]["label"], "test:one")

    def test_agy_cli_falls_back_to_response_json_text(self):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        payload = {"status": "SUCCESS", "response": '{"n": 7}\n'}
        proc = subprocess.CompletedProcess(args=["agy"], returncode=0, stdout=json.dumps(payload), stderr="")

        llm = L.LLM(backend="agy-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        with mock.patch.object(L.subprocess, "run", return_value=proc):
            self.assertEqual(llm.ask_json("sys", "usr", schema, label="test:fallback"), {"n": 7})

    def test_agy_cli_raises_usage_limit_without_retrying(self):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        payload = {"status": "ERROR", "error": "Quota exhausted: weekly usage limit reached"}
        proc = subprocess.CompletedProcess(args=["agy"], returncode=1, stdout=json.dumps(payload), stderr="")

        llm = L.LLM(backend="agy-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        with mock.patch.object(L.subprocess, "run", return_value=proc) as run_mock:
            with self.assertRaises(L.UsageLimit):
                llm.ask_json("sys", "usr", schema, label="test:quota")
        self.assertEqual(run_mock.call_count, 1)


class TestAgyWiringAndClaimReuse(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def test_pilot_ask_serve_accept_agy_cli_and_model_override(self):
        seen_pilot = []
        with mock.patch.object(M, "list_channel", return_value=VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=fake_extract), \
             mock.patch.object(M, "organize", return_value={"themes": [], "unplaced": 0}), \
             mock.patch.object(M, "render", return_value="<html></html>"), \
             mock.patch.object(M, "LLM", side_effect=lambda *a, **k: seen_pilot.append(a) or None):
            self.assertEqual(
                M.main(["pilot", "--channel", "https://www.youtube.com/@x", "--all", "--source", "captions",
                        "--data", "data/ch1", "--backend", "agy-cli"]),
                0,
            )
            self.assertEqual(
                M.main(["pilot", "--channel", "https://www.youtube.com/@x", "--all", "--source", "captions",
                        "--data", "data/ch2", "--backend", "agy-cli", "--model", "claude-sonnet-5-5-high"]),
                0,
            )
        self.assertEqual(seen_pilot[0][0], "agy-cli")
        self.assertEqual(seen_pilot[0][1], "claude-opus-5-5-high")
        self.assertEqual(seen_pilot[1][0], "agy-cli")
        self.assertEqual(seen_pilot[1][1], "claude-sonnet-5-5-high")

        with mock.patch.object(A, "ask", return_value=("ok", {"question": "q"})), \
             mock.patch.object(A, "LLM") as ask_llm:
            self.assertEqual(A.main(["q", "--data", "data/ch1", "--backend", "agy-cli"]), 0)
        self.assertEqual(ask_llm.call_args[0][0], "agy-cli")
        self.assertEqual(ask_llm.call_args[0][1], "claude-opus-5-5-high")

        class FakeServer:
            def __init__(self, addr, handler):
                pass
            def serve_forever(self):
                raise KeyboardInterrupt

        with mock.patch.object(S, "ThreadingHTTPServer", FakeServer), \
             mock.patch.object(S, "make_handler", return_value=object), \
             mock.patch.object(S, "LLM") as serve_llm:
            self.assertEqual(
                S.main(["--data", "data/ch1", "--port", "0", "--backend", "agy-cli", "--model", "claude-sonnet-5-5-high"]),
                0,
            )
        self.assertEqual(serve_llm.call_args[0][0], "agy-cli")
        self.assertEqual(serve_llm.call_args[0][1], "claude-sonnet-5-5-high")

    def test_pilot_reuses_existing_valid_claims_across_backend_change(self):
        d = Path("data/ch")
        (d / "claims").mkdir(parents=True)
        existing = {
            "video_id": "vid1",
            "title": "One",
            "upload_date": "20260101",
            "url": "https://www.youtube.com/watch?v=vid1",
            "claims": [
                {
                    "id": "vid1#0000",
                    "video_id": "vid1",
                    "claim": "original opus claim",
                    "quote": "The sky is green.",
                    "start": 0.0,
                }
            ],
            "rejected": [],
            "filler": [],
            "coverage": {
                "claim_coverage_pct": 100.0,
                "marked_filler": 0,
                "unaccounted": 0,
                "sentences": 1,
            },
            "passes": [],
            "duration": 60,
            "subtitle_kind": "fake",
        }
        claim_path = d / "claims" / "vid1.json"
        original_text = json.dumps(existing, indent=1)
        claim_path.write_text(original_text)
        os.utime(claim_path, (1700000000, 1700000000))

        with mock.patch.object(M, "list_channel", return_value=VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=fake_extract) as extract_mock, \
             mock.patch.object(M, "organize", return_value={"themes": [], "unplaced": 0}), \
             mock.patch.object(M, "render", return_value="<html></html>"), \
             mock.patch.object(M, "LLM", return_value=None):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@x", "--all",
                "--source", "captions", "--data", str(d), "--backend", "agy-cli",
            ])

        self.assertEqual(rc, 0)
        self.assertEqual(extract_mock.call_count, 0)
        self.assertEqual(claim_path.read_text(), original_text)
        self.assertEqual(int(claim_path.stat().st_mtime), 1700000000)
        ledger_lines = [json.loads(line) for line in (d / "ledger" / "claims.jsonl").read_text().splitlines()]
        self.assertEqual(len(ledger_lines), 1)
        self.assertEqual(ledger_lines[0]["claim"], "original opus claim")

    def test_pilot_reextracts_invalid_or_mismatched_claims(self):
        d = Path("data/ch")
        (d / "claims").mkdir(parents=True)
        claim_path = d / "claims" / "vid1.json"
        # Mismatched subtitle_kind should force re-extraction.
        claim_path.write_text(json.dumps({
            "video_id": "vid1",
            "title": "One",
            "upload_date": "20260101",
            "claims": [],
            "rejected": [],
            "coverage": {"claim_coverage_pct": 100.0, "marked_filler": 0, "unaccounted": 0, "sentences": 1},
            "subtitle_kind": "old-kind",
        }))

        with mock.patch.object(M, "list_channel", return_value=VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=fake_extract) as extract_mock, \
             mock.patch.object(M, "organize", return_value={"themes": [], "unplaced": 0}), \
             mock.patch.object(M, "render", return_value="<html></html>"), \
             mock.patch.object(M, "LLM", return_value=None):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@x", "--all",
                "--source", "captions", "--data", str(d), "--backend", "agy-cli",
            ])

        self.assertEqual(rc, 0)
        self.assertEqual(extract_mock.call_count, 1)
        saved = json.loads(claim_path.read_text())
        self.assertEqual(saved["claims"][0]["claim"], "fresh claim")


if __name__ == "__main__":
    unittest.main()
