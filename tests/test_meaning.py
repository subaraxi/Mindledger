"""The "may be reversed" warning: plain code that spots a "not" on one side only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mindledger import meaning
from mindledger.ask import ask
from mindledger.meaning import claim_warning, may_reverse, said_before
from mindledger.render import render


def sentence(text):
    return {0: {"i": 0, "start": 0.0, "text": text}}


class TestReversals(unittest.TestCase):
    def test_claim_drops_the_not(self):
        self.assertIn("the quote says", may_reverse("Rust is a good language.", "Rust is not a good language"))
        self.assertIn("the quote says", may_reverse("I like it.", "I don't like it"))
        self.assertIn("the quote says", may_reverse("I know what to do.", "I don't know what to do"))

    def test_claim_adds_a_not(self):
        # these words alone look reversed; with the sentence before them they are not (see TestContext)
        self.assertIn("the claim says", may_reverse("Go error handling is not wrong; the syntax is fucked up.",
                                                    "go error handling is wrong i think they fucked up the syntax"))

    def test_quote_cut_off_right_after_the_not(self):
        c = {"claim": "Rust is a good language.", "quote": "think Rust is a good language", "sentence_ids": [0]}
        self.assertIn("just before", claim_warning(c, sentence("I do not think Rust is a good language.")))
        c["quote"] = "Rust is a good language"
        self.assertIn("just before", claim_warning(c, sentence("I don’t think Rust is a good language.")))
        self.assertIsNone(claim_warning(c, sentence("I do think Rust is a good language.")))

    def test_said_before(self):
        self.assertEqual(said_before("Well, I do not think so.", "think so"), "Well, I do not")
        self.assertEqual(said_before("Think so.", "think so"), "")


class TestFairClaimsAreLeftAlone(unittest.TestCase):
    def test_no_warning(self):
        for claim, quote in [
            ("Rust is a good language.", "Rust is a good language"),
            ("I don't like Rust.", "I do not like Rust"),
            ("I hate Rust.", "I don't like Rust"),                       # denies in another word
            ("We're using modern approaches.", "no we're using modern approaches"),  # "no" as an answer
            ("It is a nice day.", "it's a nice day isn't it"),            # tag question
            ("They moved to Bali.", "they moved, I don't know, to Bali"),  # filler
            ("Money helps.", "money helps but it is not everything"),      # the "not" is about something else
        ]:
            with self.subTest(claim):
                self.assertIsNone(may_reverse(claim, quote))


class TestContext(unittest.TestCase):
    """False alarms found on 25 Dec 2026 by reading the speech around the quote."""

    def warn(self, claim, quote, before=""):
        by_id = {4: {"i": 4, "start": 0.0, "text": before}, 5: {"i": 5, "start": 1.0, "text": quote}}
        return claim_warning({"claim": claim, "quote": quote, "sentence_ids": [5]}, by_id)

    def test_a_not_in_the_sentence_before_explains_the_claim(self):
        claim, quote = "Go error handling is not wrong.", "go error handling is wrong i think they fucked up the syntax"
        self.assertIsNone(self.warn(claim, quote, "can your go do that right so it's not like"))
        self.assertIsNotNone(self.warn(claim, quote, "let me show you the next part of the code"))

    def test_its_not_like_is_sarcasm(self):
        self.assertIsNone(self.warn("People do follow a cult leader who is a man.",
                                    "It's not like people would follow a cult leader who is a man."))

    def test_a_question_that_answers_itself(self):
        self.assertIsNone(self.warn("Registering a license shouldn't cost anything.", "Why should that cost anything?"))
        self.assertIsNone(self.warn("Doctors can't really have solutions.", "How can a doctor really have solutions?"))
        self.assertIsNone(self.warn("If you were born into billions of dollars, you would go to space.",
                                    "if you were born into billions of dollars, you think you wouldn't go to space."))

    def test_the_not_is_about_a_word_the_other_side_does_not_have(self):
        self.assertIsNone(self.warn("Not trusting people is actually very logical.", "I mean, it's actually very logical."))
        self.assertIsNone(self.warn("Jobs are so depressing.", "oh i haven't touched on jobs oh jobs are so depressing"))

    def test_no_as_an_interjection_and_questions(self):
        for claim, quote in [
            ("The purpose of life is to help other people.", "people love to say oh no the purpose of life is to help other people"),
            ("Nine to fives make me more depressed.", "no nine to fives make me really depressed more depressed than ever"),
            ("There's nothing you can do.", "So what can you do?"),
            ("People act as if you shouldn't dare want to feel good.", "How dare somebody want to feel good"),
            ("The speaker asks whether Nix is a lazy language.", "because of that isn't nix um actually a lazy language"),
        ]:
            with self.subTest(claim):
                self.assertIsNone(self.warn(claim, quote))
        self.assertIsNotNone(self.warn("There is evidence for that.", "there is no evidence for that"))

    def test_real_flips_are_still_caught(self):
        self.assertIsNotNone(self.warn("The only thing needed in here was to check the boundary.",
                                       "That's the only thing that wasn't needed in here.", "Everything's fine."))
        self.assertIsNotNone(self.warn("I can't remember exactly.", "i can remember what exactly"))


C = {"id": "v#0", "video_id": "v", "claim": "Rust is a good language.", "quote": "Rust is not a good language", "kind": "claim",
     "start": 1.0, "support": 1.0, "sentence_ids": [0], "title": "T", "upload_date": "20260101"}
TREE = {"themes": [{"name": "A", "subthemes": [{"name": "B", "groups": [{"label": "C", "ids": ["v#0"]}]}]}]}
COV = {"sentences": 1, "covered_by_claims": 1, "marked_filler": 0, "unaccounted": 0, "claim_coverage_pct": 100.0}


class TestShown(unittest.TestCase):
    def test_map_page_tags_the_card_and_counts_it(self):
        v = {"video_id": "v", "title": "T", "url": "u", "upload_date": "20260101", "coverage": COV, "rejected": [], "claims": [C]}
        page = render(TREE, [C], [v], [], "@x", {"v#0": "why"})
        self.assertIn(">may be reversed: why</span>", page)
        self.assertIn("<b>1</b>claims flagged &ldquo;may be reversed&rdquo;", page)
        self.assertNotIn(">may be reversed: ", render(TREE, [C], [v], [], "@x"))

    def folder(self, d):
        for p, x in (("ledger/claims.jsonl", C), ("map/tree.json", TREE), ("claims/v.json", {"coverage": COV}),
                     ("transcripts/v.json", {"sentences": [{"i": 0, "start": 0, "text": "Rust is not a good language."}]})):
            (Path(d) / p).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / p).write_text(json.dumps(x))
        return Path(d)

    def test_answer_warns_next_to_the_quote(self):
        class FakeLLM:
            def ask_json(self, system, prompt, schema, label=""):
                if label == "ask:route":
                    return {"groups": [0], "search_words": []}
                return {"relevant": [{"id": "v#0", "why": "x"}], "summary": [{"text": "He likes Rust.", "ids": ["v#0"]}]}
        with tempfile.TemporaryDirectory() as d:
            text, record = ask(FakeLLM(), "Rust?", self.folder(d))
        self.assertIn("MAY BE REVERSED", text)
        self.assertIn("the quote says", record["quotes"][0]["warning"])

    def test_all_warnings_reads_a_channel_folder(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(list(meaning.all_warnings([C], self.folder(d))), ["v#0"])


if __name__ == "__main__":
    unittest.main()
