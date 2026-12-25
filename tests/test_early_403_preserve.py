"""Tests for preserving cached transcripts/claims/ledger/state on early YouTube HTTP 403 and offline rebuild."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import asr
from mindledger import handoff as H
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


def seed_cached_video(d: Path, vid: str, sentences: list[str], title: str, upload_date: str) -> tuple[Path, Path]:
    t = make_whisper_transcript(vid, sentences, title=title, upload_date=upload_date)
    r = make_whisper_claims(t)
    tp = d / "transcripts" / f"{vid}.json"
    cp = d / "claims" / f"{vid}.json"
    tp.parent.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(json.dumps(t, indent=1))
    cp.write_text(json.dumps(r, indent=1))
    return tp, cp


class TestEarly403PreserveAndRebuild(unittest.TestCase):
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

    def test_http_403_on_video_1_stops_downloads_but_preserves_cached_videos_and_ledger(self):
        d = Path("data/ch_403")
        videos = [
            {"id": "new1", "duration": 60, "title": "New One"},
            {"id": "new2", "duration": 60, "title": "New Two"},
            {"id": "new3", "duration": 60, "title": "New Three"},
            {"id": "new4", "duration": 60, "title": "New Four"},
            {"id": "cached1", "duration": 60, "title": "Cached One"},
            {"id": "cached2", "duration": 60, "title": "Cached Two"},
        ]
        tp1, cp1 = seed_cached_video(d, "cached1", ["First quote.", "Second quote."], "Cached One", "20260101")
        tp2, cp2 = seed_cached_video(d, "cached2", ["Third quote."], "Cached Two", "20260102")
        for p in (tp1, cp1, tp2, cp2):
            os.utime(p, (1700000200, 1700000200))
        cp1_before, cp2_before = cp1.read_text(), cp2.read_text()

        def refuse_download(vid, audio_dir, raw_dir, pause=20):
            raise asr.DownloadError(f"{vid}: audio download failed: ERROR: unable to download video data: HTTP Error 403: Forbidden")

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(asr, "download_audio", side_effect=refuse_download) as dl_mock, \
             mock.patch.object(M, "extract_video", side_effect=AssertionError("must not call LLM")) as extract_mock, \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm), \
             mock.patch("time.sleep"):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 3)
        # Attempted new1, new2, new3 (3 consecutive 403s); once downloads_blocked=True, never retried YouTube on new4
        self.assertEqual([c.args[0] for c in dl_mock.call_args_list], ["new1", "new2", "new3"])
        self.assertEqual(extract_mock.call_count, 0)

        # Cached transcript/claim files remain untouched
        self.assertEqual(cp1.read_text(), cp1_before)
        self.assertEqual(cp2.read_text(), cp2_before)
        self.assertEqual(int(cp1.stat().st_mtime), 1700000200)
        self.assertEqual(int(cp2.stat().st_mtime), 1700000200)

        # Ledger rebuilt with all 3 cached claims in channel order
        ledger_rows = [json.loads(line) for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual(len(ledger_rows), 3)
        self.assertEqual([r["id"] for r in ledger_rows], ["cached1#0000", "cached1#0001", "cached2#0000"])
        self.assertEqual(ledger_rows[0]["title"], "Cached One")
        self.assertEqual(ledger_rows[2]["upload_date"], "20260102")

        # state.json and HANDOFF.md reflect 2/6 completed, 3 claims, 4 remaining
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["cached1", "cached2"])
        self.assertEqual(st["remaining_ids"], ["new1", "new2", "new3", "new4"])
        self.assertEqual(st["http_403_ids"], ["new1", "new2", "new3"])
        self.assertEqual(st["total_videos"], 6)
        self.assertEqual(st["total_claims"], 3)
        self.assertEqual(st["last_exit_code"], 3)
        self.assertEqual(st["last_exit_reason"], "YouTube refused audio download (4 videos remaining)")

        handoff = (d / "HANDOFF.md").read_text()
        self.assertIn("2/6 videos completed (3 claims, quotes checked); 4 remaining, 0 failed", handoff)
        self.assertIn("**Next video:** `new1`", handoff)

        # mindledger status reports true 2/6 (3 claims)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_status = M.main(["status", "--data", str(d)])
        self.assertEqual(rc_status, 0)
        self.assertIn("2/6 videos (3 claims)", buf.getvalue())
        self.assertIn("exit 3", buf.getvalue())

    def test_http_403_skips_unextracted_transcript_when_downloads_blocked(self):
        d = Path("data/ch_403_partial")
        videos = [
            {"id": "new1", "duration": 60, "title": "New One"},
            {"id": "new2", "duration": 60, "title": "New Two"},
            {"id": "new3", "duration": 60, "title": "New Three"},
            {"id": "cached_ok", "duration": 60, "title": "Cached OK"},
            {"id": "transcript_only", "duration": 60, "title": "Transcript Only"},
            {"id": "new4", "duration": 60, "title": "New Four"},
        ]
        seed_cached_video(d, "cached_ok", ["Cached sentence."], "Cached OK", "20260101")
        t_only = make_whisper_transcript("transcript_only", ["Not extracted yet."], title="Transcript Only")
        (d / "transcripts" / "transcript_only.json").write_text(json.dumps(t_only, indent=1))

        def refuse_download(vid, audio_dir, raw_dir, pause=20):
            raise asr.DownloadError(f"{vid}: audio download failed: HTTP Error 403: Forbidden")

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(asr, "download_audio", side_effect=refuse_download) as dl_mock, \
             mock.patch.object(M, "extract_video", side_effect=AssertionError("must not call LLM")) as extract_mock, \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm), \
             mock.patch("time.sleep"):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 3)
        self.assertEqual([c.args[0] for c in dl_mock.call_args_list], ["new1", "new2", "new3"])
        self.assertEqual(extract_mock.call_count, 0)
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["cached_ok"])
        self.assertEqual(st["remaining_ids"], ["new1", "new2", "new3", "transcript_only", "new4"])
        self.assertEqual(st["total_claims"], 1)
        ledger_rows = [json.loads(line) for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in ledger_rows], ["cached_ok#0000"])

    def test_usage_limit_on_video_1_preserves_later_cached_videos_in_state_and_ledger(self):
        d = Path("data/ch_quota_early")
        videos = [
            {"id": "new1", "duration": 60, "title": "New One"},
            {"id": "cached1", "duration": 60, "title": "Cached One"},
        ]
        # new1 already has a transcript so it reaches extract_video, while cached1 is already complete on disk
        t_new1 = make_whisper_transcript("new1", ["Fresh sentence."], title="New One")
        (d / "transcripts").mkdir(parents=True, exist_ok=True)
        (d / "transcripts" / "new1.json").write_text(json.dumps(t_new1, indent=1))
        seed_cached_video(d, "cached1", ["Saved quote."], "Cached One", "20260101")

        with mock.patch.object(M, "list_channel", return_value=videos), \
             mock.patch.object(M, "extract_video", side_effect=L.UsageLimit("5-hour limit")), \
             mock.patch.object(M, "LLM", side_effect=self._make_stub_llm):
            rc = M.main([
                "pilot", "--channel", "https://www.youtube.com/@demo", "--all",
                "--source", "whisper", "--data", str(d), "--backend", "codex-cli",
            ])

        self.assertEqual(rc, 2)
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["cached1"])
        self.assertEqual(st["remaining_ids"], ["new1"])
        self.assertEqual(st["total_videos"], 2)
        self.assertEqual(st["total_claims"], 1)
        ledger_rows = [json.loads(line) for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in ledger_rows], ["cached1#0000"])

    def test_offline_rebuild_and_status_restore_wiped_state_and_ledger_without_network(self):
        d = Path("data/ch_rebuild")
        selection = [
            {"id": "new1", "duration": 60, "title": "New One"},
            {"id": "new2", "duration": 60, "title": "New Two"},
            {"id": "cached1", "duration": 60, "title": "Cached One"},
            {"id": "cached2", "duration": 60, "title": "Cached Two"},
        ]
        seed_cached_video(d, "cached1", ["Quote A.", "Quote B."], "Cached One", "20260101")
        seed_cached_video(d, "cached2", ["Quote C."], "Cached Two", "20260102")
        (d / "selection.json").write_text(json.dumps(selection, indent=1))
        (d / "ledger").mkdir(parents=True, exist_ok=True)
        (d / "ledger" / "claims.jsonl").write_text("")
        H.save_state_and_handoff(d, {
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
            "fallback": ["codex-cli", "agy-cli"],
            "completed_ids": [],
            "remaining_ids": [v["id"] for v in selection],
            "failed_ids": [],
            "total_videos": 4,
            "total_claims": 0,
            "last_exit_code": 3,
            "last_exit_reason": "YouTube refused audio download (4 videos remaining)",
            "recheck": {"status": "pending", "exit_code": None, "checked_at": None, "summary": None},
            "serve_port": 8766,
        })

        # Even read-only status before rebuild sees cached videos on disk without writing files
        state_before_status = (d / "state.json").read_text()
        info = H.inspect_data_dir(d)
        self.assertEqual(info["completed"], 2)
        self.assertEqual(info["total"], 4)
        self.assertEqual(info["claims"], 3)
        self.assertEqual((d / "state.json").read_text(), state_before_status)

        # Offline rebuild must not call YouTube or any LLM
        with mock.patch.object(M, "list_channel", side_effect=AssertionError("no network")), \
             mock.patch.object(asr, "download_audio", side_effect=AssertionError("no download")), \
             mock.patch.object(M, "extract_video", side_effect=AssertionError("no LLM")):
            rc = M.main(["rebuild", "--data", str(d)])

        self.assertEqual(rc, 0)
        ledger_rows = [json.loads(line) for line in (d / "ledger" / "claims.jsonl").read_text().splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in ledger_rows], ["cached1#0000", "cached1#0001", "cached2#0000"])
        st = json.loads((d / "state.json").read_text())
        self.assertEqual(st["completed_ids"], ["cached1", "cached2"])
        self.assertEqual(st["remaining_ids"], ["new1", "new2"])
        self.assertEqual(st["total_videos"], 4)
        self.assertEqual(st["total_claims"], 3)
        self.assertEqual(st["last_exit_code"], 3)
        self.assertEqual(st["last_exit_reason"], "YouTube refused audio download (2 videos remaining)")
        handoff = (d / "HANDOFF.md").read_text()
        self.assertIn("2/4 videos completed (3 claims, quotes checked); 2 remaining, 0 failed", handoff)
        self.assertIn("**Next video:** `new1`", handoff)


if __name__ == "__main__":
    unittest.main()
