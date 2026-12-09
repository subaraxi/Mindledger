"""The plain-code parts of `ask`: search, candidate list, and the judge that decides
which parts of the AI's answer are shown. No AI calls."""

import unittest

import json
import tempfile
from pathlib import Path

from mindledger.ask import BM25, candidates, check_answer, report, word_counts

CLAIMS = {
    "v1#0001": {"id": "v1#0001", "video_id": "v1", "claim": "Psychiatrists keep people coming back.",
                "quote": "if psychiatrists are so great why do people keep going back", "upload_date": "20260301",
                "start": 75.0, "title": "Video One"},
    "v2#0002": {"id": "v2#0002", "video_id": "v2", "claim": "Therapy helped him once.",
                "quote": "therapy actually helped me that one time", "upload_date": "20251201",
                "start": 3725.4, "title": "Video Two"},
    "v3#0003": {"id": "v3#0003", "video_id": "v3", "claim": "Rent is too high.",
                "quote": "the rent is just way too high", "upload_date": "20260101", "start": 5.0, "title": "Video Three"},
}
OUTSIDE = {"videos": 3, "sentences": 100, "filler": 4, "unaccounted": 2}


def found(c):
    return True


class TestSearch(unittest.TestCase):
    def test_bm25_finds_word_and_ranks_it_first(self):
        bm = BM25({k: c["claim"] + " " + c["quote"] for k, c in CLAIMS.items()})
        self.assertEqual(bm.top("what about psychiatrists", 5), ["v1#0001"])

    def test_bm25_no_match_is_empty(self):
        bm = BM25({k: c["claim"] for k, c in CLAIMS.items()})
        self.assertEqual(bm.top("volcanoes", 5), [])

    def test_candidates_groups_first_no_duplicates_unknown_skipped_capped(self):
        out = candidates([["v3#0003", "nope#1"], ["v1#0001"]], ["v1#0001", "v2#0002"], CLAIMS, cap=10)
        self.assertEqual(out, ["v3#0003", "v1#0001", "v2#0002"])
        self.assertEqual(candidates([["v3#0003", "v1#0001"]], ["v2#0002"], CLAIMS, cap=2), ["v3#0003", "v1#0001"])


class TestJudge(unittest.TestCase):
    def test_invented_id_is_dropped_and_its_summary_sentence_too(self):
        ans = {"relevant": [{"id": "v1#0001", "why": "a"}, {"id": "v9#0999", "why": "made up"}],
               "summary": [{"text": "He doubts psychiatrists.", "ids": ["v1#0001"]},
                           {"text": "He loves pills.", "ids": ["v9#0999"]}]}
        r = check_answer(ans, set(CLAIMS), CLAIMS, found)
        self.assertEqual([x["id"] for x in r["kept"]], ["v1#0001"])
        self.assertEqual(r["dropped"][0]["id"], "v9#0999")
        self.assertEqual([s["text"] for s in r["summary"]], ["He doubts psychiatrists."])
        self.assertEqual(r["dropped_summary"][0]["text"], "He loves pills.")

    def test_real_claim_not_offered_as_candidate_is_dropped(self):
        ans = {"relevant": [{"id": "v3#0003", "why": "x"}], "summary": []}
        r = check_answer(ans, {"v1#0001"}, CLAIMS, found)
        self.assertEqual((r["kept"], r["dropped"][0]["id"]), ([], "v3#0003"))

    def test_quote_missing_from_transcript_is_dropped(self):
        ans = {"relevant": [{"id": "v1#0001", "why": "x"}], "summary": [{"text": "s", "ids": ["v1#0001"]}]}
        r = check_answer(ans, set(CLAIMS), CLAIMS, lambda c: False)
        self.assertEqual(r["kept"], [])
        self.assertEqual(r["dropped"][0]["reason"], "quote not found again in the transcript")
        self.assertEqual(r["summary"], [])

    def test_summary_sentence_without_ids_is_dropped(self):
        ans = {"relevant": [{"id": "v1#0001", "why": "x"}], "summary": [{"text": "General opinion.", "ids": []}]}
        r = check_answer(ans, set(CLAIMS), CLAIMS, found)
        self.assertEqual((r["summary"], r["dropped_summary"][0]["reason"]), ([], "cites no kept claim"))

    def test_kept_quotes_are_oldest_first_and_duplicates_once(self):
        ans = {"relevant": [{"id": "v1#0001", "why": "x"}, {"id": "v2#0002", "why": "y"}, {"id": "v1#0001", "why": "x"}],
               "summary": []}
        r = check_answer(ans, set(CLAIMS), CLAIMS, found)
        self.assertEqual([x["id"] for x in r["kept"]], ["v2#0002", "v1#0001"])


class TestWordCounts(unittest.TestCase):
    def test_counts_sentences_with_word_start_match_in_every_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "transcripts").mkdir()
            sents = [{"i": 0, "start": 0, "text": "The Eiffel Tower is tall."}, {"i": 1, "start": 1, "text": "Towers everywhere."},
                     {"i": 2, "start": 2, "text": "Um."}]
            (Path(d) / "transcripts" / "a.json").write_text(json.dumps({"sentences": sents}))
            (Path(d) / "transcripts" / "b.json").write_text(json.dumps({"sentences": [{"i": 0, "start": 0, "text": "Paris!"}]}))
            total, counts = word_counts("What about the Eiffel Tower?", ["Paris", "eiffel"], Path(d))
        self.assertEqual(total, 4)
        self.assertEqual(counts, {"eiffel": 1, "tower": 2, "paris": 1})


class TestReport(unittest.TestCase):
    def test_not_found_says_how_much_was_searched_and_what_was_not(self):
        text = report("Volcanoes?", {"kept": [], "dropped": [], "summary": [], "dropped_summary": []}, CLAIMS, 3, OUTSIDE)
        self.assertIn("NOT FOUND among the 3 claims (of 3) picked by map groups + word search.", text)
        self.assertIn("2 of 100 spoken sentences are in no claim and 4 were marked filler", text)

    def test_not_found_lists_word_counts_over_all_sentences(self):
        empty = {"kept": [], "dropped": [], "summary": [], "dropped_summary": []}
        text = report("Volcanoes?", empty, CLAIMS, 3, OUTSIDE, (500, {"volcanoes": 0, "lava": 2}))
        self.assertIn("Word check over all 500 spoken sentences of 3 videos", text)
        self.assertIn("  volcanoes: 0\n  lava: 2", text)

    def test_found_shows_exact_quote_time_and_link(self):
        ans = {"relevant": [{"id": "v2#0002", "why": "y"}], "summary": [{"text": "It helped once.", "ids": ["v2#0002"]}]}
        text = report("Therapy?", check_answer(ans, set(CLAIMS), CLAIMS, found), CLAIMS, 3, OUTSIDE)
        self.assertIn("  - It helped once. [1]", text)
        self.assertIn("[1] 2025-12-01  Video Two  at 1:02:05", text)
        self.assertIn('"therapy actually helped me that one time"', text)
        self.assertIn("https://www.youtube.com/watch?v=v2&t=3725", text)


if __name__ == "__main__":
    unittest.main()
