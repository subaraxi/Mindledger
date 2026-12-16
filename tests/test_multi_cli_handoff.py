"""Tests for multi-CLI adapters, automatic failover, state.json/HANDOFF.md, status, resume, and AGENTS.md."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import llm as L
from mindledger import render as R

REPO_ROOT = Path(__file__).resolve().parent.parent
TWO_VIDEOS = [
    {"id": "vid1", "duration": 60, "title": "First Video"},
    {"id": "vid2", "duration": 90, "title": "Second Video"},
]


def fake_transcript(raw, vid):
    text = f"Statement from {vid}."
    return {
        "video_id": vid,
        "title": "First Video" if vid == "vid1" else "Second Video",
        "upload_date": "20260101" if vid == "vid1" else "20260102",
        "url": f"https://www.youtube.com/watch?v={vid}",
        "duration": 60 if vid == "vid1" else 90,
        "subtitle_kind": "fake",
        "sentences": [{"i": 0, "text": text, "start": 0.0}],
    }


def make_claims_result(t, tag="claim"):
    vid = t["video_id"]
    quote = t["sentences"][0]["text"]
    return {
        "video_id": vid,
        "title": t["title"],
        "upload_date": t["upload_date"],
        "url": t.get("url", f"https://www.youtube.com/watch?v={vid}"),
        "claims": [
            {
                "id": f"{vid}#0000",
                "video_id": vid,
                "claim": f"{tag} for {vid}",
                "kind": "claim",
                "quote": quote,
                "start": 0.0,
                "support": 1.0,
                "sentence_ids": [0],
            }
        ],
        "rejected": [],
        "filler": [],
        "coverage": {
            "sentences": len(t["sentences"]),
            "covered_by_claims": len(t["sentences"]),
            "marked_filler": 0,
            "unaccounted": 0,
            "unaccounted_ids": [],
            "claim_coverage_pct": 100.0,
            "accounted_pct": 100.0,
        },
        "passes": [],
    }


class TestMultiCliAdaptersAndFailover(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name) / "cache"
        self.cost_log = Path(self.tmp.name) / "costs.jsonl"
        self.schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_claude_cli_never_passes_bare_and_parses_structured_output(self):
        payload = {"structured_output": {"ok": True}, "total_cost_usd": 0.01}
        proc = subprocess.CompletedProcess(args=["claude"], returncode=0, stdout=json.dumps(payload), stderr="")
        llm = L.LLM(backend="claude-cli", cache_dir=self.cache_dir, cost_log=self.cost_log)
        with mock.patch.object(L.subprocess, "run", return_value=proc) as run_mock:
            out = llm.ask_json("System.", "Prompt.", self.schema, label="t:claude")
        self.assertEqual(out, {"ok": True})
        cmd = run_mock.call_args[0][0]
        self.assertNotIn("--bare", cmd)
        self.assertIn("-p", cmd)
        self.assertIn("--output-format", cmd)
        self.assertIn("--json-schema", cmd)

    def test_codex_cli_adapter_uses_schema_and_output_files_and_stdin(self):
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["input"] = kwargs.get("input")
            schema_file = Path(cmd[cmd.index("--output-schema") + 1])
            out_file = Path(cmd[cmd.index("-o") + 1])
            captured["schema_written"] = json.loads(schema_file.read_text())
            out_file.write_text(json.dumps({"ok": True}))
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        llm = L.LLM(backend="codex-cli", model="gpt-5.4", cache_dir=self.cache_dir, cost_log=self.cost_log)
        with mock.patch.object(L.subprocess, "run", side_effect=fake_run):
            out = llm.ask_json("Be strict.", "Check item.", self.schema, label="t:codex")

        self.assertEqual(out, {"ok": True})
        cmd = captured["cmd"]
        self.assertEqual(cmd[1], "exec")
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertIn("--sandbox", cmd)
        self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
        self.assertEqual(cmd[cmd.index("-m") + 1], "gpt-5.4")
        self.assertEqual(cmd[-1], "-")
        self.assertEqual(captured["schema_written"], self.schema)
        self.assertIn("Be strict.", captured["input"])
        self.assertIn("Check item.", captured["input"])

    def test_custom_cli_adapter_with_cli_cmd_and_env_var(self):
        script = Path(self.tmp.name) / "fake_custom.py"
        script.write_text(
            "import json, pathlib, sys\n"
            "prompt_p, schema_p, out_p, model = sys.argv[1:5]\n"
            "assert pathlib.Path(prompt_p).read_text().strip()\n"
            "assert json.loads(pathlib.Path(schema_p).read_text())['type'] == 'object'\n"
            "pathlib.Path(out_p).write_text(json.dumps({'ok': model == 'my-model'}))\n"
        )
        template = f"python3 {script} {{prompt_file}} {{schema_file}} {{output_file}} {{model}}"

        llm1 = L.LLM(
            backend="custom-cli",
            model="my-model",
            cache_dir=self.cache_dir,
            cost_log=self.cost_log,
            cli_cmd=template,
        )
        self.assertEqual(llm1.ask_json("Sys", "Usr", self.schema, label="t:custom1"), {"ok": True})

        with mock.patch.dict(os.environ, {"MINDLEDGER_CLI_CMD": template}):
            llm2 = L.LLM(
                backend="custom-cli",
                model="my-model",
                cache_dir=Path(self.tmp.name) / "cache2",
                cost_log=self.cost_log,
            )
            self.assertEqual(llm2.ask_json("Sys", "Usr2", self.schema, label="t:custom2"), {"ok": True})

    def test_failover_on_usage_limit_logs_and_succeeds_on_next_cli(self):
        def fake_run(cmd, **kwargs):
            bin_name = Path(cmd[0]).name
            if bin_name == "agy":
                payload = {"status": "ERROR", "error": "5-hour usage limit reached"}
                return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=json.dumps(payload), stderr="")
            if bin_name == "codex":
                out_file = Path(cmd[cmd.index("-o") + 1])
                out_file.write_text(json.dumps({"ok": True}))
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
            raise AssertionError(f"unexpected command: {cmd}")

        llm = L.LLM(
            backend="agy-cli",
            cache_dir=self.cache_dir,
            cost_log=self.cost_log,
            fallback=["codex-cli", "claude-cli"],
        )
        with mock.patch.object(L.subprocess, "run", side_effect=fake_run):
            out = llm.ask_json("Sys", "Usr", self.schema, label="t:failover")

        self.assertEqual(out, {"ok": True})
        self.assertEqual(llm.backend, "codex-cli")
        rows = [json.loads(line) for line in self.cost_log.read_text().splitlines()]
        failovers = [r for r in rows if r.get("event") == "failover"]
        self.assertEqual(len(failovers), 1)
        self.assertEqual(failovers[0]["from_backend"], "agy-cli")
        self.assertEqual(failovers[0]["to_backend"], "codex-cli")
        # Render must stay compatible with failover rows in costs.jsonl
        html = R.render({"themes": []}, [], [], rows, "test")
        self.assertIn("Mindledger: test", html)

    def test_failover_on_auth_or_deprecation_error(self):
        def fake_run(cmd, **kwargs):
            bin_name = Path(cmd[0]).name
            if bin_name == "codex":
                return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="Error: authentication failed, not logged in")
            if bin_name == "claude":
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout=json.dumps({"structured_output": {"ok": True}, "total_cost_usd": 0.02}), stderr=""
                )
            raise AssertionError(f"unexpected command: {cmd}")

        llm = L.LLM(
            backend="codex-cli",
            cache_dir=self.cache_dir,
            cost_log=self.cost_log,
            fallback=["claude-cli"],
        )
        with mock.patch.object(L.subprocess, "run", side_effect=fake_run):
            out = llm.ask_json("Sys", "Usr", self.schema, label="t:authfail")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(llm.backend, "claude-cli")

    def test_backend_auto_selects_first_available_cli(self):
        def fake_which(name):
            return "/usr/bin/codex" if name == "codex" else None

        with mock.patch.object(L.shutil, "which", side_effect=fake_which), \
             mock.patch.object(Path, "is_file", return_value=False):
            llm = L.LLM(backend="auto", cache_dir=self.cache_dir, cost_log=self.cost_log)
        self.assertEqual(llm.backend, "codex-cli")
        self.assertEqual(llm.model, L.default_model_for("codex-cli"))

    def test_fallback_supports_backend_model_syntax(self):
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            bin_name = Path(cmd[0]).name
            if bin_name == "codex":
                return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="429 rate limit exceeded")
            if bin_name == "agy":
                payload = {"status": "SUCCESS", "structured_output": {"ok": True}}
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps(payload), stderr="")
            raise AssertionError(cmd)

        llm = L.LLM(
            backend="codex-cli",
            cache_dir=self.cache_dir,
            cost_log=self.cost_log,
            fallback="codex-cli,agy-cli:gemini-4-carbon-medium",
        )
        with mock.patch.object(L.subprocess, "run", side_effect=fake_run):
            out = llm.ask_json("Sys", "Usr", self.schema, label="t:fbmodel")
        self.assertEqual(out, {"ok": True})
        self.assertEqual(llm.backend, "agy-cli")
        self.assertEqual(llm.model, "gemini-4-carbon-medium")
        self.assertNotIn("-m", seen_cmds[0])
        self.assertEqual(seen_cmds[1][seen_cmds[1].index("--model") + 1], "gemini-4-carbon-medium")


class TestHandoffStateStatusResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def _make_stub_llm(self, backend, model, cache_dir, cost_log, effort="high", fallback=None, cli_cmd=None):
        stub = mock.MagicMock()
        stub.backend = "agy-cli" if backend == "auto" else backend
        stub.model = model or L.default_model_for(stub.backend)
        stub.fallback = list(fallback or [])
        return stub

    def test_pilot_writes_provenance_state_and_handoff_on_exit_0_2_3_and_sigint(self):
        # 1) Exit 2 (UsageLimit on vid2)
        d2 = Path("data/ch_exit2")

        def extract_hit_limit(llm, t, workers=4):
            if t["video_id"] == "vid2":
                raise L.UsageLimit("5-hour limit")
            return make_claims_result(t, tag="agy")

        with mock.patch.object(M, "list_channel", return_value=TWO_VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=extract_hit_limit), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "captions", "--data", str(d2), "--backend", "agy-cli",
            ])
        self.assertEqual(rc, 2)
        c1 = json.loads((d2 / "claims" / "vid1.json").read_text())
        self.assertEqual(c1["provenance"]["backend"], "agy-cli")
        self.assertEqual(c1["provenance"]["model"], "claude-opus-5-5-high")
        self.assertIn("at", c1["provenance"])
        st2 = json.loads((d2 / "state.json").read_text())
        self.assertEqual(st2["last_exit_code"], 2)
        self.assertEqual(st2["completed_ids"], ["vid1"])
        self.assertEqual(st2["remaining_ids"], ["vid2"])
        self.assertTrue((d2 / "HANDOFF.md").exists())
        self.assertIn("resume --data", (d2 / "HANDOFF.md").read_text())

        # 2) Exit 3 (YouTube audio refusal on vid2)
        d3 = Path("data/ch_exit3")

        def whisper_refuse_second(D, vid, n, total, holder):
            if vid == "vid2":
                return None
            t = fake_transcript(None, vid)
            t["subtitle_kind"] = M.asr.KIND
            M._write(D / "transcripts" / f"{vid}.json", t)
            return t

        with mock.patch.object(M, "list_channel", return_value=TWO_VIDEOS), \
             mock.patch.object(M, "_whisper_transcript", side_effect=whisper_refuse_second), \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_claims_result(t)), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc3 = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d3), "--backend", "agy-cli",
            ])
        self.assertEqual(rc3, 3)
        st3 = json.loads((d3 / "state.json").read_text())
        self.assertEqual(st3["last_exit_code"], 3)
        self.assertEqual(st3["completed_ids"], ["vid1"])
        self.assertEqual(st3["remaining_ids"], ["vid2"])

        # 3) SIGINT / KeyboardInterrupt during vid2
        di = Path("data/ch_sigint")

        def extract_interrupt(llm, t, workers=4):
            if t["video_id"] == "vid2":
                raise KeyboardInterrupt()
            return make_claims_result(t)

        with mock.patch.object(M, "list_channel", return_value=TWO_VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=extract_interrupt), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rci = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "captions", "--data", str(di), "--backend", "agy-cli",
            ])
        self.assertEqual(rci, 130)
        sti = json.loads((di / "state.json").read_text())
        self.assertEqual(sti["last_exit_code"], 130)
        self.assertEqual(sti["completed_ids"], ["vid1"])
        self.assertEqual(sti["remaining_ids"], ["vid2"])

    def test_cross_backend_resume_reuses_vid1_and_runs_recheck_and_status(self):
        d = Path("data/ch_resume")

        # Step 1: initial run stops on vid2 with UsageLimit under agy-cli
        def extract_run1(llm, t, workers=4):
            if t["video_id"] == "vid2":
                raise L.UsageLimit("quota")
            return make_claims_result(t, tag="from-agy")

        with mock.patch.object(M, "list_channel", return_value=TWO_VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=extract_run1), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc1 = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "captions", "--data", str(d), "--backend", "agy-cli",
            ])
        self.assertEqual(rc1, 2)

        vid1_claim = d / "claims" / "vid1.json"
        vid1_transcript = d / "transcripts" / "vid1.json"
        os.utime(vid1_claim, (1700000100, 1700000100))
        os.utime(vid1_transcript, (1700000100, 1700000100))
        vid1_claim_before = vid1_claim.read_text()

        # Step 2: resume with codex-cli -> reuses vid1 untouched, extracts vid2, builds map, auto-runs recheck.py
        extracted_vids = []

        def extract_run2(llm, t, workers=4):
            extracted_vids.append((t["video_id"], llm.backend, llm.model))
            return make_claims_result(t, tag="from-codex")

        def fake_organize(llm, claims, workers=4):
            return {
                "themes": [
                    {
                        "name": "All",
                        "subthemes": [
                            {"name": "General", "groups": [{"label": "Claims", "ids": [c["id"] for c in claims]}]}
                        ],
                    }
                ],
                "unplaced": 0,
            }

        with mock.patch.object(M, "list_channel", return_value=TWO_VIDEOS), \
             mock.patch.object(M, "download_subs", return_value=[]), \
             mock.patch.object(M, "build_transcript", side_effect=fake_transcript), \
             mock.patch.object(M, "extract_video", side_effect=extract_run2), \
             mock.patch.object(M, "organize", side_effect=fake_organize), \
             mock.patch.object(M, "render", return_value="<html>ok</html>"), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc2 = M.main(["resume", "--data", str(d), "--backend", "codex-cli", "--fallback", "claude-cli"])

        self.assertEqual(rc2, 0)
        self.assertEqual(extracted_vids, [("vid2", "codex-cli", L.default_model_for("codex-cli"))])
        # vid1 files completely untouched
        self.assertEqual(vid1_claim.read_text(), vid1_claim_before)
        self.assertEqual(int(vid1_claim.stat().st_mtime), 1700000100)
        self.assertEqual(int(vid1_transcript.stat().st_mtime), 1700000100)
        # vid2 has codex-cli provenance
        c2 = json.loads((d / "claims" / "vid2.json").read_text())
        self.assertEqual(c2["provenance"]["backend"], "codex-cli")
        # state.json updated with exit 0 and recheck passed
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["last_exit_code"], 0)
        self.assertEqual(st["remaining_ids"], [])
        self.assertEqual(st["completed_ids"], ["vid1", "vid2"])
        self.assertEqual(st["recheck"]["status"], "passed")
        self.assertEqual(st["recheck"]["exit_code"], 0)

        # Step 3: status command shows folder progress, port, exit reason, and recheck state
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_status = M.main(["status"])
        self.assertEqual(rc_status, 0)
        out = buf.getvalue()
        self.assertIn("data/ch_resume", out)
        self.assertIn("2/2", out)
        self.assertIn("passed", out)
        self.assertIn(str(st["serve_port"]), out)

    def test_agents_md_and_claude_md_symlink_exist(self):
        agents = REPO_ROOT / "AGENTS.md"
        claude = REPO_ROOT / "CLAUDE.md"
        self.assertTrue(agents.is_file(), "AGENTS.md missing")
        self.assertTrue(claude.is_symlink(), "CLAUDE.md must be a symlink to AGENTS.md")
        self.assertEqual(os.readlink(claude), "AGENTS.md")
        text = agents.read_text()
        self.assertIn("mindledger status", text)
        self.assertIn("mindledger resume", text)
        self.assertIn("exit 3", text)


if __name__ == "__main__":
    unittest.main()
