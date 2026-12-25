"""`mindledger add` (one video, captions, no AI, no graphics card) and `mindledger check`.
A small fake yt-dlp stands in for YouTube. No network."""

import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mindledger import __main__ as M
from mindledger import add as ADD
from mindledger import fetch
from mindledger.mcp import Library

ROOT = Path(__file__).resolve().parent.parent
VID = "AAAAAAAAAAA"
FAKE = '''
import json, sys
from pathlib import Path
here, a = Path(__file__).parent, sys.argv[1:]
with (here / "calls").open("a") as f: f.write(json.dumps(a) + "\\n")
if (here / "error").exists():
    print((here / "error").read_text(), file=sys.stderr); sys.exit(1)
if "-J" in a:
    print((here / "info.json").read_text())
else:
    code, out = a[a.index("--sub-langs") + 1], a[a.index("-o") + 1]
    p = Path(out.replace("%(id)s", "AAAAAAAAAAA").replace("%(ext)s", code + ".vtt"))
    p.write_text("WEBVTT\\n\\n00:00:01.000 --> 00:00:04.000\\nI do like plain " + code + " onions.\\n\\n"
                 "00:00:05.000 --> 00:00:08.000\\nGoodbye my friends.\\n")
'''


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.d = self.tmp / "videos"
        (self.tmp / "fake.py").write_text(FAKE)
        self.info("en-US", auto=["fr", "en", "en-orig", "fr-orig"])
        for p in (mock.patch.object(fetch, "YTDLP", [sys.executable, str(self.tmp / "fake.py")]),
                  mock.patch.object(Path, "home", return_value=self.tmp / "home"),
                  ):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)

    def info(self, language, subs=(), auto=()):
        entry = [{"ext": "vtt", "url": "x"}]
        (self.tmp / "info.json").write_text(json.dumps({
            "id": VID, "title": "Onions", "upload_date": "20260301", "duration": 9, "language": language,
            "subtitles": {k: entry for k in subs}, "automatic_captions": {k: entry for k in auto}}))

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = M.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def calls(self):
        p = self.tmp / "calls"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def transcript(self):
        return json.loads((self.d / "transcripts" / f"{VID}.json").read_text())


class TestAdd(Base):
    def test_one_link_gives_a_transcript_that_check_and_search_can_use(self):
        code, out = self.run_main("add", f"https://www.youtube.com/watch?v={VID}&t=5", "--data", str(self.d))
        self.assertEqual(code, 0, out)
        self.assertEqual(self.transcript()["title"], "Onions")
        self.assertIn(str(self.d), out)
        self.assertIn("claude mcp add", out)
        self.assertIn("codex mcp add", out)
        self.assertIn("FOUND WORD FOR WORD", Library([self.d]).check_quote("goodbye my friends"))
        self.assertIn("&t=5", Library([self.d]).search("friends"))

    def test_the_spoken_language_is_taken_not_a_translation(self):
        self.run_main("add", VID, "--data", str(self.d))
        self.assertIn("en-orig", self.transcript()["sentences"][0]["text"])
        self.assertEqual(self.transcript()["subtitle_kind"], "automatic")

    def test_captions_made_by_a_person_come_first(self):
        self.info("fr", subs=["en", "fr"], auto=["en", "fr", "fr-orig"])
        self.run_main("add", VID, "--data", str(self.d))
        self.assertIn("plain fr onions", self.transcript()["sentences"][0]["text"])
        self.assertEqual((self.transcript()["subtitle_kind"], self.transcript()["language"]), ("manual", "fr"))

    def test_only_a_translation_is_refused(self):
        self.info("fr", subs=["en"], auto=["en", "de"])
        code, out = self.run_main("add", VID, "--data", str(self.d))
        self.assertEqual(code, 1)
        self.assertIn("translation", out)
        self.assertFalse((self.d / "transcripts").exists())

    def test_unknown_language_asks_and_lang_answers(self):
        self.info(None, subs=["en", "de"])
        code, out = self.run_main("add", VID, "--data", str(self.d))
        self.assertEqual(code, 1)
        self.assertIn("--lang", out)
        self.assertIn("en, de", out)
        self.assertEqual(self.run_main("add", VID, "--lang", "de", "--data", str(self.d))[0], 0)
        self.assertEqual(self.transcript()["language"], "de")

    def test_which_captions(self):
        def pick(language, subs, auto, lang=None):
            try:
                return ADD.pick_captions({"language": language, "subtitles": dict.fromkeys(subs), "automatic_captions": dict.fromkeys(auto)}, lang)
            except ADD.AddError:
                return None
        for args, want in [((("en"), [], ["en", "fr"]), ("en", "automatic")),            # nothing marked: en is the original
                           (("en-US", [], ["en", "fr"]), ("en", "automatic")),
                           ((None, [], ["fr", "en", "fr-orig"]), ("fr-orig", "automatic")),
                           (("en", [], ["en", "fr", "en-orig"], "fr"), None),               # fr is a translation
                           (("en", [], ["en", "fr"], "fr"), None),
                           (("en-US", ["en-GB", "en", "live_chat"], []), ("en", "manual")),
                           (("en", ["live_chat"], []), None)]:
            with self.subTest(args=args):
                self.assertEqual(pick(*args), want)

    def test_no_captions(self):
        self.info("en")
        code, out = self.run_main("add", VID, "--data", str(self.d))
        self.assertEqual(code, 1)
        self.assertIn("no captions", out)

    def test_a_video_already_there_is_not_touched_or_downloaded_again(self):
        self.run_main("add", VID, "--data", str(self.d))
        p, n = self.d / "transcripts" / f"{VID}.json", len(self.calls())
        before = (p.read_bytes(), p.stat().st_mtime_ns)
        code, out = self.run_main("add", VID, "--data", str(self.d))
        self.assertEqual((code, len(self.calls())), (0, n))
        self.assertIn("already", out)
        self.assertEqual((p.read_bytes(), p.stat().st_mtime_ns), before)

    def test_refused_by_youtube_stops_at_once(self):
        (self.tmp / "error").write_text("ERROR: HTTP Error 429: Too Many Requests")
        code, out = self.run_main("add", VID, "BBBBBBBBBBB", "--data", str(self.d))
        self.assertEqual((code, len(self.calls())), (3, 1))
        self.assertIn("hours", out)

    def test_other_errors_show_what_youtube_said(self):
        (self.tmp / "error").write_text("WARNING: x\nERROR: [youtube] Video unavailable")
        code, out = self.run_main("add", VID, "--data", str(self.d))
        self.assertEqual(code, 1)
        self.assertIn("Video unavailable", out)

    def test_not_a_video_link(self):
        for bad in ("https://www.youtube.com/@someone", "https://example.com/x", "hello"):
            code, out = self.run_main("add", bad, "--data", str(self.d))
            self.assertEqual((code, self.calls()), (1, []))
            self.assertIn("one video", out)

    def test_without_data_it_goes_to_the_home_folder_never_to_data(self):
        (self.tmp / "data" / "transcripts").mkdir(parents=True)
        self.assertEqual(self.run_main("add", VID)[0], 0)
        self.assertTrue((self.tmp / "home" / "Mindledger" / "my-videos" / "transcripts" / f"{VID}.json").exists())
        self.assertEqual(list((self.tmp / "data" / "transcripts").iterdir()), [])


class TestCheck(Base):
    def test_check_from_the_command_line(self):
        self.run_main("add", VID)
        code, out = self.run_main("check", "goodbye my friends")
        self.assertEqual(code, 0)
        self.assertIn("FOUND WORD FOR WORD", out)
        code, out = self.run_main("check", "goodbye dear friends")
        self.assertEqual(code, 1)
        self.assertIn("NOT FOUND", out)

    def test_nothing_added_yet(self):
        code, out = self.run_main("check", "goodbye my friends")
        self.assertEqual(code, 2)
        self.assertIn("mindledger add", out)


class TestSearchWithoutClaims(Base):
    def test_a_claimed_video_uses_claims_and_an_added_one_its_sentences(self):
        self.run_main("add", VID, "--data", str(self.d))
        p = self.d / "transcripts" / "BBBBBBBBBBB.json"
        p.write_text(json.dumps({"video_id": "BBBBBBBBBBB", "title": "Two", "upload_date": "20260301",
                                 "sentences": [{"i": 0, "start": 1.0, "text": "My friends grow onions."}]}))
        (self.d / "ledger").mkdir()
        (self.d / "ledger" / "claims.jsonl").write_text(json.dumps({
            "id": "BBBBBBBBBBB#0000", "video_id": "BBBBBBBBBBB", "claim": "Friends grow onions.", "quote": "friends grow onions",
            "sentence_ids": [0], "start": 1.0, "title": "Two", "upload_date": "20260301"}) + "\n")
        out = Library([self.d]).search("friends")
        self.assertIn("Goodbye my friends.", out)
        self.assertEqual(out.count("   AI note:"), 1)


class TestNoTracebacks(Base):
    def test_missing_ytdlp_is_a_sentence_not_a_traceback(self):
        with mock.patch.object(fetch, "YTDLP", ["no-such-yt-dlp"]):
            for argv in (["add", VID], ["pilot", "--channel", "https://www.youtube.com/@x", "--data", str(self.d)]):
                with self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
                    M.main(argv)
                self.assertIn("yt-dlp", str(e.exception))

    def test_ask_on_an_empty_folder(self):
        code, out = self.run_main("ask", "what about onions", "--data", str(self.tmp / "nope"))
        self.assertEqual(code, 1)
        self.assertIn("claims.jsonl", out)

    def test_no_arguments_shows_how_to_start(self):
        code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("mindledger add", out)


class TestPackage(unittest.TestCase):
    def test_the_install_file_names_a_real_command_and_ships_the_page(self):
        try:
            import tomllib
        except ImportError:
            self.skipTest("needs Python 3.11")
        t = tomllib.loads((ROOT / "pyproject.toml").read_text())
        module, func = t["project"]["scripts"]["mindledger"].split(":")
        self.assertTrue(callable(getattr(importlib.import_module(module), func)))
        for f in t["tool"]["setuptools"]["package-data"]["mindledger"]:
            self.assertTrue((ROOT / "mindledger" / f).exists())
        self.assertTrue(any(d.startswith("yt-dlp") for d in t["project"]["dependencies"]))


if __name__ == "__main__":
    unittest.main()
