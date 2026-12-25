"""`mindledger mcp`: the three tools, and the real stdio protocol (a child process, one JSON message per line).
No AI calls, no network."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mindledger.mcp import Library, Server, ToolError

ROOT = Path(__file__).resolve().parent.parent
MODERN = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": MODERN, "io.modelcontextprotocol/clientCapabilities": {}}

COOKING = [
    (0.0, "Welcome back to the kitchen."),
    (4.2, "I do not think"),
    (6.0, "expensive knives are worth the money."),
    (12.5, "So you just, like, need to stop being afraid of burning the onions."),
    (20.0, "My C++ friend burns everything."),
    (31.0, "The heart is good for stock."),
    (40.0, "I do not think copper pans are better."),
    (50.0, "Goodbye."),
]


def make_channel(d: Path, handle: str, video: str, sentences, claims) -> Path:
    for sub in ("transcripts", "ledger"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps({"channel": f"https://www.youtube.com/@{handle}"}))
    (d / "transcripts" / f"{video}.json").write_text(json.dumps({
        "video_id": video, "title": f"{handle} talks", "upload_date": "20260301", "duration": 60,
        "sentences": [{"i": i, "start": t, "text": s} for i, (t, s) in enumerate(sentences)]}))
    (d / "ledger" / "claims.jsonl").write_text("".join(json.dumps({
        "id": f"{video}#{n:04d}", "video_id": video, "claim": claim, "quote": quote, "sentence_ids": ids,
        "start": sentences[ids[0]][0], "title": f"{handle} talks", "upload_date": "20260301"}) + "\n"
        for n, (claim, quote, ids) in enumerate(claims)))
    return d


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cook = make_channel(self.tmp / "cook", "cook", "AAAAAAAAAAA", COOKING, [
            ("Expensive knives are worth the money.", "expensive knives are worth the money", [2]),
            ("Do not fear burning the onions.", "need to stop being afraid of burning the onions", [3]),
            ("His C++ friend burns everything.", "My C++ friend burns everything.", [4]),
            ("He sells onions on the moon.", "I sell onions on the moon", [5]),  # not in the transcript
            ("Copper pans are better.", "copper pans are better", [6]),
        ])
        self.garden = make_channel(self.tmp / "garden", "garden", "BBBBBBBBBBB",
                                   [(3.0, "Plant the onions in spring."), (9.0, "Goodbye.")],
                                   [("Onions go in the ground in spring.", "Plant the onions in spring.", [0])])


class TestSearch(Base):
    def test_a_match_has_title_date_time_quote_and_link_to_the_second(self):
        out = Library([self.cook]).search("what does he think about onions?")
        for part in ("need to stop being afraid of burning the onions", "cook talks", "2026-03-01", "0:12",
                     "https://www.youtube.com/watch?v=AAAAAAAAAAA&t=12", "AAAAAAAAAAA"):
            self.assertIn(part, out)

    def test_a_quote_no_longer_in_the_transcript_is_left_out_and_counted(self):
        out = Library([self.cook]).search("onions")
        self.assertNotIn("moon", out)
        self.assertIn("1 left out", out)

    def test_may_be_reversed_warning_is_shown(self):
        self.assertIn("MAY BE REVERSED", Library([self.cook]).search("copper pans"))
        self.assertNotIn("MAY BE REVERSED", Library([self.cook]).search("C++"))

    def test_limit_says_how_many_more_there_are(self):
        out = Library([self.cook, self.garden]).search("onions", limit=1)
        self.assertEqual(out.count("https://"), 1)
        self.assertIn("1 of 3", out)

    def test_nothing_found_says_what_was_searched(self):
        out = Library([self.cook]).search("volcanoes")
        self.assertIn("NO MATCH", out)
        self.assertIn("5 claims", out)
        self.assertIn("volcanoes: 0", out)

    def test_word_spoken_but_in_no_claim_is_admitted(self):
        self.assertIn("kitchen: 1", Library([self.cook]).search("kitchen"))

    def test_whole_word_comes_before_a_word_that_only_starts_the_same(self):
        d = make_channel(self.tmp / "psy", "psy", "GGGGGGGGGGG", [
            (1.0, "Psychologists are wrong."), (2.0, "Now if psychiatrists are so great, why do people keep going back to them?")],
            [("Psychologists are wrong.", "Psychologists are wrong.", [0]),
             ("He asks why people return to a psychiatrist.", "if psychiatrists are so great, why do people keep going back to them", [1])])
        out = Library([d]).search("psychiatrists")
        self.assertLess(out.index("if psychiatrists"), out.index("Psychologists"))
        self.assertIn("2 of 2", out)
        self.assertIn("start with the same 5 letters", out)

    def test_honest_about_the_claim_line(self):
        self.assertIn("written by an AI", Library([self.cook]).search("onions"))


class TestCheckQuote(Base):
    def test_found_word_for_word_ignores_case_and_punctuation(self):
        out = Library([self.cook]).check_quote("Stop being afraid, of burning the ONIONS")
        self.assertIn("FOUND WORD FOR WORD", out)
        self.assertIn("&t=12", out)
        self.assertIn("So you just, like, need to stop", out)
        self.assertIn("does not mean", out)

    def test_changed_wording_is_not_found_and_the_closest_sentence_is_given(self):
        out = Library([self.cook, self.garden]).check_quote("you have to stop being afraid of burning the onions")
        self.assertIn("NOT FOUND", out)
        self.assertNotIn("FOUND WORD FOR WORD", out)
        self.assertIn("So you just, like, need to stop being afraid of burning the onions.", out)
        self.assertIn("&t=12", out)

    def test_one_video_is_not_called_videos(self):
        self.assertIn("1 video of @cook", Library([self.cook]).check_quote("goodbye"))

    def test_whole_words_only(self):
        self.assertIn("NOT FOUND", Library([self.cook]).check_quote("art is good for stock"))

    def test_quote_across_two_sentences_shows_both(self):
        out = Library([self.cook]).check_quote("not think expensive knives are worth")
        self.assertIn("FOUND WORD FOR WORD", out)
        self.assertIn("I do not think expensive knives are worth the money.", out)

    def test_closest_can_span_two_sentences(self):
        out = Library([self.cook]).check_quote("I do not believe expensive knives are worth the money")
        self.assertIn("NOT FOUND", out)
        self.assertIn("I do not think expensive knives are worth the money.", out)

    def test_quote_cut_right_after_a_not_is_warned(self):
        d = make_channel(self.tmp / "rust", "rust", "CCCCCCCCCCC", [(1.0, "I do not think Rust is good.")], [])
        out = Library([d]).check_quote("Rust is good")
        self.assertIn("FOUND WORD FOR WORD", out)
        self.assertIn('said "not" just before', out)

    def test_found_in_two_channels_lists_both(self):
        out = Library([self.cook, self.garden]).check_quote("goodbye")
        self.assertIn("@cook", out)
        self.assertIn("@garden", out)
        self.assertIn("very short", out)

    def test_same_words_with_others_between_are_explained(self):
        out = Library([self.cook]).check_quote("need to be afraid of onions")
        self.assertIn("NOT FOUND", out)
        self.assertIn("with other words between them", Library([self.cook]).check_quote("need stop onions"))

    def test_nothing_alike(self):
        out = Library([self.cook]).check_quote("zebras juggle quietly")
        self.assertIn("NOT FOUND", out)
        self.assertIn("no sentence shares", out)

    def test_works_without_a_ledger(self):
        (self.cook / "ledger" / "claims.jsonl").unlink()
        lib = Library([self.cook])
        self.assertIn("FOUND WORD FOR WORD", lib.check_quote("welcome back to the kitchen"))
        out = lib.search("onions")  # no claims: the spoken sentences are searched instead
        self.assertIn("So you just, like, need to stop", out)
        self.assertIn("8 spoken sentences", out)
        self.assertNotIn("AI note", out)


class TestOpenMoment(Base):
    def test_shows_the_sentences_around_and_marks_the_one(self):
        out = Library([self.cook]).open_moment("AAAAAAAAAAA", 14, around=1)
        self.assertIn("> 0:12", out)
        self.assertIn("expensive knives", out)
        self.assertIn("C++ friend", out)
        self.assertNotIn("Welcome", out)
        self.assertIn("&t=14", out)

    def test_the_seconds_given_by_check_quote_open_that_very_sentence(self):
        lib = Library([self.cook])  # the sentence starts at 12.5 s and is reported as 12
        self.assertIn("seconds 12\n", lib.check_quote("burning the onions"))
        self.assertIn("> 0:12  So you just", lib.open_moment("AAAAAAAAAAA", 12))

    def test_accepts_a_link_and_a_clock_time(self):
        lib = Library([self.cook])
        self.assertEqual(lib.open_moment("https://youtu.be/AAAAAAAAAAA?t=3", "0:14"), lib.open_moment("AAAAAAAAAAA", 14))

    def test_errors_are_clear(self):
        lib = Library([self.cook])
        for video, seconds, message in [("ZZZZZZZZZZZ", 1, "ZZZZZZZZZZZ"), ("../../etc/passwd", 1, "video"),
                                        ("AAAAAAAAAAA", 61, "1:00"), ("AAAAAAAAAAA", -1, "seconds"),
                                        ("AAAAAAAAAAA", "soon", "seconds"), ("AAAAAAAAAAA", float("nan"), "seconds")]:
            with self.subTest(video=video, seconds=seconds), self.assertRaisesRegex(ToolError, message):
                lib.open_moment(video, seconds)


class TestChannels(Base):
    def test_one_channel_can_be_picked(self):
        lib = Library([self.cook, self.garden])
        for name in ("@garden", "garden", "GARDEN"):
            out = lib.search("onions", channel=name)
            self.assertIn("Plant the onions", out)
            self.assertNotIn("afraid", out)
        with self.assertRaisesRegex(ToolError, "@cook, @garden"):
            lib.search("onions", channel="nobody")

    def test_missing_folder_is_a_clear_error(self):
        with self.assertRaisesRegex(ToolError, "nope"):
            Library([self.tmp / "nope"]).check_quote("hello there")

    def test_one_missing_folder_does_not_hide_the_others_but_is_said(self):
        out = Library([self.cook, self.tmp / "nope"]).check_quote("zebras juggle quietly")
        self.assertIn("NOT SEARCHED", out)
        self.assertIn("nope", out)

    def test_a_broken_transcript_is_said_not_hidden(self):
        (self.cook / "transcripts" / "DDDDDDDDDDD.json").write_text("{broken")
        out = Library([self.cook]).check_quote("zebras juggle quietly")
        self.assertIn("NOT SEARCHED", out)
        self.assertIn("DDDDDDDDDDD", out)

    def test_new_transcripts_are_seen_without_a_restart(self):
        lib = Library([self.garden])
        self.assertIn("NOT FOUND", lib.check_quote("water the tomatoes daily"))
        make_channel(self.garden, "garden", "EEEEEEEEEEE", [(1.0, "Water the tomatoes daily.")], [])
        self.assertIn("FOUND WORD FOR WORD", lib.check_quote("water the tomatoes daily"))

    def test_nothing_is_written(self):
        def snapshot():
            return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in self.tmp.rglob("*")}
        before, lib = snapshot(), Library([self.cook, self.garden])
        lib.search("onions"), lib.check_quote("no such words"), lib.open_moment("AAAAAAAAAAA", 5)
        self.assertEqual(snapshot(), before)


class TestStdio(Base):
    """The real thing: `python3 -m mindledger mcp` as a child process."""

    def talk(self, messages, *data, raw=False):
        args = [x for d in data or (self.cook,) for x in ("--data", str(d))]
        text = messages if raw else "".join(json.dumps(m) + "\n" for m in messages)
        p = subprocess.run([sys.executable, "-m", "mindledger", "mcp", *args], input=text.encode(),
                           capture_output=True, timeout=30, cwd=self.tmp, env={**os.environ, "PYTHONPATH": str(ROOT)})
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        self.assertNotIn(b"Traceback", p.stderr)
        return [json.loads(line) for line in p.stdout.decode().splitlines()]  # fails if stdout has anything else

    def hello(self, version="2025-11-25"):
        return [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
                    "protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"}]

    def call(self, i, name, arguments, **extra):
        return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": arguments, **extra}}

    def test_older_clients_with_a_handshake(self):
        r = self.talk(self.hello() + [{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                                      {"jsonrpc": "2.0", "id": "two", "method": "tools/list"},
                                      self.call(3, "check_quote", {"quote": "welcome back to the kitchen"})])
        self.assertEqual([x["id"] for x in r], [0, 1, "two", 3])
        self.assertEqual(r[0]["result"]["protocolVersion"], "2025-11-25")
        self.assertIn("tools", r[0]["result"]["capabilities"])
        self.assertEqual(r[1]["result"], {})
        tools = r[2]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["search", "check_quote", "open_moment"])
        for t in tools:
            self.assertTrue(t["annotations"]["readOnlyHint"])
            self.assertEqual(t["inputSchema"]["type"], "object")
        self.assertIn("FOUND WORD FOR WORD", r[3]["result"]["content"][0]["text"])
        self.assertFalse(r[3]["result"]["isError"])

    def test_version_is_agreed(self):
        self.assertEqual(self.talk(self.hello("2024-11-05"))[0]["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(self.talk(self.hello("1999-01-01"))[0]["result"]["protocolVersion"], "2025-11-25")

    def test_newest_clients_without_a_handshake(self):
        r = self.talk([{"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": META}},
                       {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": META}},
                       self.call(3, "search", {"query": "onions"}, _meta=META)])
        self.assertEqual(r[0]["result"]["supportedVersions"], [MODERN])
        for x in r:
            self.assertEqual(x["result"]["resultType"], "complete")
        for x in r[:2]:
            self.assertIn("ttlMs", x["result"])
            self.assertIn(x["result"]["cacheScope"], ("public", "private"))
        self.assertIn("burning the onions", r[2]["result"]["content"][0]["text"])

    def test_newest_protocol_errors(self):
        bad = {**META, "io.modelcontextprotocol/protocolVersion": "1900-01-01"}
        partial = {"io.modelcontextprotocol/protocolVersion": MODERN}
        r = self.talk([{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": bad}},
                       {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": partial}},
                       {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}])
        self.assertEqual([x["error"]["code"] for x in r], [-32022, -32602, -32602])
        self.assertEqual(r[0]["error"]["data"], {"supported": [MODERN], "requested": "1900-01-01"})

    def test_bad_messages_do_not_stop_the_server(self):
        text = "".join(json.dumps(m) + "\n" for m in self.hello()) + "not json\n[]\n42\n\n" + "".join(
            json.dumps(m) + "\n" for m in [{"jsonrpc": "2.0", "id": 5, "method": "nope"},
                                          self.call(6, "delete_everything", {}),
                                          {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": [1]},
                                          {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}},
                                          {"jsonrpc": "2.0", "id": 8, "method": "ping"}])
        r = self.talk(text, raw=True)
        self.assertEqual([x.get("error", {}).get("code") for x in r[1:]],
                         [-32700, -32600, -32600, -32601, -32602, -32602, None])
        self.assertNotIn("id", r[1])
        self.assertEqual(r[-1], {"jsonrpc": "2.0", "id": 8, "result": {}})

    def test_bad_arguments_are_tool_errors_the_ai_can_read(self):
        cases = [("search", {}, "query"), ("search", {"query": 5}, "query"), ("search", {"query": "  "}, "query"),
                 ("search", {"query": "onions", "limit": 0}, "limit"), ("search", {"query": "onions", "limit": True}, "limit"),
                 ("search", {"query": "onions", "wat": 1}, "wat"), ("check_quote", {"quote": "?!"}, "quote"),
                 ("open_moment", {"video_id": "AAAAAAAAAAA"}, "seconds"), ("open_moment", {"video_id": 1, "seconds": 1}, "video_id")]
        r = self.talk(self.hello() + [self.call(n, name, a) for n, (name, a, _) in enumerate(cases, 1)])
        for x, (name, a, word) in zip(r[1:], cases, strict=True):
            with self.subTest(name=name, a=a):
                self.assertTrue(x["result"]["isError"])
                self.assertIn(word, x["result"]["content"][0]["text"])

    def test_missing_folder_starts_and_answers_with_a_tool_error(self):
        r = self.talk(self.hello() + [self.call(1, "search", {"query": "onions"})], self.tmp / "nope")
        self.assertTrue(r[1]["result"]["isError"])
        self.assertIn("nope", r[1]["result"]["content"][0]["text"])

    def test_two_folders(self):
        r = self.talk(self.hello() + [self.call(1, "search", {"query": "onions"})], self.cook, self.garden)
        text = r[1]["result"]["content"][0]["text"]
        self.assertIn("@cook", text)
        self.assertIn("@garden", text)

    def test_non_english_text_survives_the_wire(self):
        d = make_channel(self.tmp / "ru", "ru", "FFFFFFFFFFF", [(1.0, "Я не люблю холодный суп.")], [])
        r = self.talk(self.hello() + [self.call(1, "check_quote", {"quote": "не люблю холодный суп"})], d)
        self.assertIn("Я не люблю холодный суп.", r[1]["result"]["content"][0]["text"])


class TestInternalError(Base):
    def test_a_broken_state_file_does_not_stop_the_server(self):
        (self.cook / "state.json").write_text("{broken")
        self.assertIn("FOUND WORD FOR WORD", Library([self.cook]).check_quote("welcome back to the kitchen"))

    def test_a_bug_is_an_error_message_not_a_crash(self):
        lib = Library([self.cook])
        lib.search = lambda **k: 1 / 0
        s = Server(lib)
        s.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
        with self.assertLogs("mindledger.mcp", "ERROR"):
            r = s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "x"}}})
        self.assertEqual(r["error"]["code"], -32603)


if __name__ == "__main__":
    unittest.main()
