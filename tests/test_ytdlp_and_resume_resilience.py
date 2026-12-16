"""Tests for 2026 yt-dlp downloader options, 3-consecutive-403 threshold, and cached channel list on resume."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import asr
from mindledger import llm as L


def make_whisper_transcript(vid: str, sentences: list[str], title: str | None = None, upload_date: str = "20260101") -> dict:
    return {
        "video_id": vid,
        "title": title or f"Title {vid}",
        "upload_date": upload_date,
        "url": f"https://www.youtube.com/watch?v={vid}",
        "duration": 60.0,
        "subtitle_kind": asr.KIND,
        "repairs": [],
        "sentences": [{"i": i, "text": text, "start": float(i * 5)} for i, text in enumerate(sentences)],
    }


def make_whisper_claims(t: dict) -> dict:
    vid = t["video_id"]
    claims = [
        {
            "id": f"{vid}#{i:04d}",
            "video_id": vid,
            "claim": f"Claim {i} for {vid}",
            "kind": "claim",
            "quote": s["text"],
            "start": s["start"],
            "support": 1.0,
            "sentence_ids": [s["i"]],
        }
        for i, s in enumerate(t["sentences"])
    ]
    return {
        "video_id": vid,
        "title": t["title"],
        "upload_date": t["upload_date"],
        "url": t["url"],
        "duration": t["duration"],
        "subtitle_kind": t["subtitle_kind"],
        "claims": claims,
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


def seed_cached_video(d: Path, vid: str, sentences: list[str], title: str, upload_date: str = "20260101") -> tuple[Path, Path]:
    t = make_whisper_transcript(vid, sentences, title=title, upload_date=upload_date)
    r = make_whisper_claims(t)
    tp = d / "transcripts" / f"{vid}.json"
    cp = d / "claims" / f"{vid}.json"
    tp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(json.dumps(t, indent=1))
    cp.write_text(json.dumps(r, indent=1))
    return tp, cp


class FakeWhisperWorker:
    device = {"device": "cuda", "model": asr.MODEL}

    def transcribe(self, video_id: str, audio: Path, info: dict, out: Path) -> dict:
        t = make_whisper_transcript(video_id, [f"Spoken line for {video_id}."], title=info.get("title") or video_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(t, indent=1))
        return {"ok": str(out), "seconds": 0.1, "audio_seconds": 60.0, "sentences": 1}

    def close(self):
        pass


class TestYtDlpAudioCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.audio_dir = Path(self.tmp.name) / "audio"
        self.raw_dir = Path(self.tmp.name) / "raw"

    def tearDown(self):
        self.tmp.cleanup()

    def _run_download_capturing_cmd(self, *, which_map: dict[str, str], cookies=None, env=None) -> list[str]:
        captured: list[str] = []

        def fake_run(cmd, **kwargs):
            captured[:] = cmd
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            (self.audio_dir / "abc123.webm").write_bytes(b"audio")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        env_patch = dict(os.environ)
        env_patch["HOME"] = self.tmp.name
        env_patch.pop("MINDLEDGER_YT_COOKIES", None)
        if env:
            env_patch.update(env)

        with mock.patch.dict(os.environ, env_patch, clear=True), \
             mock.patch("shutil.which", side_effect=lambda name: which_map.get(name)), \
             mock.patch.object(asr.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(asr.time, "sleep"):
            if cookies is not None:
                got = asr.download_audio("abc123", self.audio_dir, self.raw_dir, pause=0, cookies=cookies)
            else:
                got = asr.download_audio("abc123", self.audio_dir, self.raw_dir, pause=0)
        self.assertIsNotNone(got)
        return captured

    def test_audio_download_cmd_includes_ipv4_sleep_js_runtime_and_no_brittle_flags(self):
        cmd = self._run_download_capturing_cmd(which_map={"node": "/usr/bin/node"})
        self.assertIn("-4", cmd)
        self.assertEqual(cmd[cmd.index("-f") + 1], "bestaudio")
        self.assertEqual(cmd[cmd.index("--sleep-requests") + 1], "1")
        self.assertEqual(cmd[cmd.index("--sleep-interval") + 1], "3")
        self.assertEqual(cmd[cmd.index("--max-sleep-interval") + 1], "8")
        self.assertIn("--js-runtimes", cmd)
        self.assertEqual(cmd[cmd.index("--js-runtimes") + 1], "node:/usr/bin/node")
        self.assertNotIn("--cookies", cmd)
        joined = " ".join(cmd)
        self.assertNotIn("player_client=android", joined)
        self.assertNotIn("--extractor-args", cmd)

    def test_audio_download_cmd_detects_multiple_js_runtimes_and_omits_when_none(self):
        cmd_both = self._run_download_capturing_cmd(which_map={"deno": "/usr/bin/deno", "node": "/usr/bin/node"})
        js_vals = [cmd_both[i + 1] for i, tok in enumerate(cmd_both) if tok == "--js-runtimes"]
        self.assertEqual(js_vals, ["deno:/usr/bin/deno", "node:/usr/bin/node"])

        # Remove previously created fake audio so download_audio runs subprocess again
        (self.audio_dir / "abc123.webm").unlink()
        cmd_none = self._run_download_capturing_cmd(which_map={})
        self.assertNotIn("--js-runtimes", cmd_none)

    def test_audio_download_cmd_supports_cookies_arg_and_env_var(self):
        cmd_arg = self._run_download_capturing_cmd(which_map={"node": "/usr/bin/node"}, cookies="/tmp/yt.cookies.txt")
        self.assertEqual(cmd_arg[cmd_arg.index("--cookies") + 1], "/tmp/yt.cookies.txt")

        (self.audio_dir / "abc123.webm").unlink()
        cmd_env = self._run_download_capturing_cmd(
            which_map={"node": "/usr/bin/node"},
            env={"MINDLEDGER_YT_COOKIES": "/tmp/env.cookies.txt"},
        )
        self.assertEqual(cmd_env[cmd_env.index("--cookies") + 1], "/tmp/env.cookies.txt")

    def test_detect_js_runtimes_falls_back_to_fnm_default_and_local_bin_when_not_in_path(self):
        fnm_node = Path(self.tmp.name) / ".local" / "share" / "fnm" / "aliases" / "default" / "bin" / "node"
        fnm_node.parent.mkdir(parents=True, exist_ok=True)
        fnm_node.write_text("#!/bin/sh\n")
        fnm_node.chmod(0o755)

        local_deno = Path(self.tmp.name) / ".local" / "bin" / "deno"
        local_deno.parent.mkdir(parents=True, exist_ok=True)
        local_deno.write_text("#!/bin/sh\n")
        local_deno.chmod(0o755)

        cmd = self._run_download_capturing_cmd(which_map={})
        js_vals = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--js-runtimes"]
        self.assertEqual(js_vals, [f"deno:{local_deno}", f"node:{fnm_node}"])


class TestThreeConsecutive403AndChannelCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old)
        self.tmp.cleanup()

    def _make_stub_llm(self, backend, model, cache_dir, cost_log, effort="high", fallback=None, cli_cmd=None):
        stub = mock.MagicMock()
        stub.backend = "codex-cli" if backend == "auto" else backend
        stub.model = model or L.default_model_for(stub.backend)
        stub.fallback = list(fallback or [])
        return stub

    def _fake_organize(self, llm, claims, workers=4):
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

    def test_isolated_single_403_at_index_1_does_not_block_remaining_videos_and_is_recorded(self):
        d = Path("data/ch_isolated_403")
        videos = [
            {"id": "premiere1", "duration": 60, "title": "Upcoming Premiere"},
            {"id": "ok1", "duration": 60, "title": "Normal Video 1"},
            {"id": "ok2", "duration": 60, "title": "Normal Video 2"},
            {"id": "cached1", "duration": 60, "title": "Cached Video"},
        ]
        seed_cached_video(d, "cached1", ["Cached quote."], "Cached Video")

        def selective_download(vid, audio_dir, raw_dir, pause=20, cookies=None):
            if vid == "premiere1":
                raise asr.DownloadError(f"{vid}: audio download failed: HTTP Error 403: Forbidden")
            audio_dir.mkdir(parents=True, exist_ok=True)
            p = audio_dir / f"{vid}.webm"
            p.write_bytes(b"audio")
            return p

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(asr, "download_audio", side_effect=selective_download) as dl_mock, \
             mock.patch.object(asr, "Whisper", side_effect=FakeWhisperWorker), \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_whisper_claims(t)), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm), \
             mock.patch("time.sleep") as sleep_mock:
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 3)
        self.assertEqual([c.args[0] for c in dl_mock.call_args_list], ["premiere1", "ok1", "ok2"])
        self.assertGreaterEqual(sleep_mock.call_count, 1)
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["ok1", "ok2", "cached1"])
        self.assertEqual(st["remaining_ids"], ["premiere1"])
        self.assertEqual(st["http_403_ids"], ["premiere1"])
        self.assertEqual(st["total_claims"], 3)
        ledger_ids = [json.loads(line)["id"] for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(ledger_ids, ["ok1#0000", "ok2#0000", "cached1#0000"])

    def test_three_consecutive_403s_stop_downloads_even_with_cached_in_between_and_preserve_cached(self):
        d = Path("data/ch_three_403")
        videos = [
            {"id": "bad1", "duration": 60, "title": "Bad 1"},
            {"id": "bad2", "duration": 60, "title": "Bad 2"},
            {"id": "cached1", "duration": 60, "title": "Cached 1"},
            {"id": "bad3", "duration": 60, "title": "Bad 3"},
            {"id": "bad4", "duration": 60, "title": "Bad 4"},
            {"id": "cached2", "duration": 60, "title": "Cached 2"},
        ]
        seed_cached_video(d, "cached1", ["Quote 1."], "Cached 1")
        seed_cached_video(d, "cached2", ["Quote 2."], "Cached 2")

        def refuse_all(vid, audio_dir, raw_dir, pause=20, cookies=None):
            raise asr.DownloadError(f"{vid}: audio download failed: ERROR: unable to download video data: HTTP Error 403: Forbidden")

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(asr, "download_audio", side_effect=refuse_all) as dl_mock, \
             mock.patch.object(M, "extract_video", side_effect=AssertionError("must not call LLM")), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm), \
             mock.patch("time.sleep") as sleep_mock:
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 3)
        # bad1, bad2, bad3 hit 403 (cached1 does NOT reset consecutive count); bad4 must NOT be attempted
        self.assertEqual([c.args[0] for c in dl_mock.call_args_list], ["bad1", "bad2", "bad3"])
        self.assertEqual(sleep_mock.call_count, 2)
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["cached1", "cached2"])
        self.assertEqual(st["remaining_ids"], ["bad1", "bad2", "bad3", "bad4"])
        self.assertEqual(st["http_403_ids"], ["bad1", "bad2", "bad3"])
        self.assertEqual(st["total_claims"], 2)
        ledger_ids = [json.loads(line)["id"] for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(ledger_ids, ["cached1#0000", "cached2#0000"])

    def test_successful_download_resets_consecutive_403_counter(self):
        d = Path("data/ch_reset_403")
        videos = [
            {"id": "bad1", "duration": 60, "title": "Bad 1"},
            {"id": "bad2", "duration": 60, "title": "Bad 2"},
            {"id": "good1", "duration": 60, "title": "Good 1"},
            {"id": "bad3", "duration": 60, "title": "Bad 3"},
            {"id": "bad4", "duration": 60, "title": "Bad 4"},
            {"id": "good2", "duration": 60, "title": "Good 2"},
        ]

        def download_fn(vid, audio_dir, raw_dir, pause=20, cookies=None):
            if vid.startswith("bad"):
                raise asr.DownloadError(f"{vid}: HTTP Error 403: Forbidden")
            audio_dir.mkdir(parents=True, exist_ok=True)
            p = audio_dir / f"{vid}.webm"
            p.write_bytes(b"audio")
            return p

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(asr, "download_audio", side_effect=download_fn) as dl_mock, \
             mock.patch.object(asr, "Whisper", side_effect=FakeWhisperWorker), \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_whisper_claims(t)), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm), \
             mock.patch("time.sleep"):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 3)
        self.assertEqual([c.args[0] for c in dl_mock.call_args_list], ["bad1", "bad2", "good1", "bad3", "bad4", "good2"])
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["good1", "good2"])
        self.assertEqual(st["http_403_ids"], ["bad1", "bad2", "bad3", "bad4"])

    def test_pilot_caches_channel_ids_and_resume_reuses_until_refresh_channel(self):
        d = Path("data/ch_cache_ids")
        initial_videos = [
            {"id": "vid1", "duration": 60, "title": "Video 1"},
            {"id": "vid2", "duration": 60, "title": "Video 2"},
        ]
        seed_cached_video(d, "vid1", ["Line one."], "Video 1")
        t2 = make_whisper_transcript("vid2", ["Line two."], title="Video 2")
        (d / "transcripts" / "vid2.json").write_text(json.dumps(t2, indent=1))

        # Step 1: initial pilot hits UsageLimit on vid2 and caches channel_video_ids in state.json
        with mock.patch.object(M, "list_channel", return_value=initial_videos) as list_mock, \
             mock.patch.object(M, "extract_video", side_effect=L.UsageLimit("quota")), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc1 = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])
        self.assertEqual(rc1, 2)
        self.assertEqual(list_mock.call_count, 1)
        st1 = json.loads((d / "state.json").read_text())
        self.assertEqual(st1["channel_video_ids"], ["vid1", "vid2"])

        # Step 2: resume WITHOUT --refresh-channel must NOT call list_channel
        with mock.patch.object(M, "list_channel", side_effect=AssertionError("must reuse cached channel list")), \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_whisper_claims(t)), \
             mock.patch.object(M, "organize", side_effect=self._fake_organize), \
             mock.patch.object(M, "render", return_value="<html>ok</html>"), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc2 = M.main(["resume", "--data", str(d), "--backend", "codex-cli"])
        self.assertEqual(rc2, 0)
        st2 = json.loads((d / "state.json").read_text())
        self.assertEqual(st2["completed_ids"], ["vid1", "vid2"])
        self.assertEqual(st2["channel_video_ids"], ["vid1", "vid2"])

        # Step 3: resume WITH --refresh-channel MUST call list_channel and pick up new vid0
        refreshed_videos = [{"id": "vid0", "duration": 60, "title": "New Video 0"}] + initial_videos
        t0 = make_whisper_transcript("vid0", ["Line zero."], title="New Video 0")
        (d / "transcripts" / "vid0.json").write_text(json.dumps(t0, indent=1))

        with mock.patch.object(M, "list_channel", return_value=refreshed_videos) as list_mock2, \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_whisper_claims(t)), \
             mock.patch.object(M, "organize", side_effect=self._fake_organize), \
             mock.patch.object(M, "render", return_value="<html>ok</html>"), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc3 = M.main(["resume", "--data", str(d), "--backend", "codex-cli", "--refresh-channel"])
        self.assertEqual(rc3, 0)
        self.assertEqual(list_mock2.call_count, 1)
        st3 = json.loads((d / "state.json").read_text())
        self.assertEqual(st3["channel_video_ids"], ["vid0", "vid1", "vid2"])
        self.assertEqual(st3["completed_ids"], ["vid0", "vid1", "vid2"])

    def test_resume_forwards_cookies_flag_to_download_audio(self):
        d = Path("data/ch_cookies_resume")
        videos = [{"id": "vid1", "duration": 60, "title": "Video 1"}]
        (d / "selection.json").parent.mkdir(parents=True, exist_ok=True)
        (d / "selection.json").write_text(json.dumps(videos, indent=1))
        M.save_state_and_handoff(d, {
            "channel": "https://www.youtube.com/@demo",
            "data_dir": str(d),
            "source": "whisper",
            "mode": "all",
            "ids": None,
            "n": 5,
            "workers": 4,
            "effort": "high",
            "last_backend": "codex-cli",
            "last_model": "default",
            "fallback": [],
            "channel_video_ids": ["vid1"],
            "completed_ids": [],
            "remaining_ids": ["vid1"],
            "failed_ids": [],
            "total_videos": 1,
            "total_claims": 0,
            "last_exit_code": 3,
            "last_exit_reason": "paused",
            "recheck": {"status": "pending", "exit_code": None, "checked_at": None, "summary": None},
            "serve_port": 8766,
        })

        seen_cookies = []

        def fake_dl(vid, audio_dir, raw_dir, pause=20, cookies=None):
            seen_cookies.append(cookies)
            audio_dir.mkdir(parents=True, exist_ok=True)
            p = audio_dir / f"{vid}.webm"
            p.write_bytes(b"audio")
            return p

        with mock.patch.object(M, "list_channel", side_effect=AssertionError("must reuse cached channel list")), \
             mock.patch.object(asr, "download_audio", side_effect=fake_dl), \
             mock.patch.object(asr, "Whisper", side_effect=FakeWhisperWorker), \
             mock.patch.object(M, "extract_video", side_effect=lambda llm, t, workers=4: make_whisper_claims(t)), \
             mock.patch.object(M, "organize", side_effect=self._fake_organize), \
             mock.patch.object(M, "render", return_value="<html>ok</html>"), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc = M.main(["resume", "--data", str(d), "--backend", "codex-cli", "--cookies", "/tmp/cookies.txt"])

        self.assertEqual(rc, 0)
        self.assertEqual(seen_cookies, ["/tmp/cookies.txt"])


if __name__ == "__main__":
    unittest.main()
