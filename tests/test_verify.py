import unittest

from mindledger.verify import coverage, normalize, support_score, verify_claims

T = {
    "sentences": [
        {"i": 0, "start": 0.0, "text": "Hi everyone, welcome back."},
        {"i": 1, "start": 2.0, "text": "Money doesn't buy happiness, they say."},
        {"i": 2, "start": 5.0, "text": "But money buys time, and time is what I want."},
        {"i": 3, "start": 9.0, "text": "Thanks for watching."},
    ]
}


class VerifyTest(unittest.TestCase):
    def test_normalize_ignores_case_punctuation_and_apostrophes(self):
        self.assertEqual(normalize("Money DOESN’T buy—happiness!"), "money doesnt buy happiness")

    def test_exact_quote_is_accepted_and_located(self):
        r = verify_claims(T, [{"claim": "Money buys time.", "quote": "money buys time, and time is what I want", "sentence_ids": [2]}])
        self.assertEqual(len(r["accepted"]), 1)
        self.assertEqual(r["accepted"][0]["sentence_ids"], [2])
        self.assertEqual(r["accepted"][0]["start"], 5.0)

    def test_invented_quote_is_rejected(self):
        r = verify_claims(T, [{"claim": "Money is evil.", "quote": "money is the root of all evil", "sentence_ids": [1]}])
        self.assertEqual(r["accepted"], [])
        self.assertEqual(r["rejected"][0]["reason"], "quote not found in transcript")

    def test_stitched_quote_is_rejected(self):
        # Words from two places glued together do not occur contiguously.
        r = verify_claims(T, [{"claim": "x", "quote": "money doesnt buy time", "sentence_ids": [1, 2]}])
        self.assertEqual(r["accepted"], [])

    def test_quote_across_sentences_spans_both(self):
        r = verify_claims(T, [{"claim": "x y", "quote": "buy happiness, they say. But money buys time", "sentence_ids": [1, 2]}])
        self.assertEqual(r["accepted"][0]["sentence_ids"], [1, 2])

    def test_wrong_sentence_ids_are_corrected_and_flagged(self):
        r = verify_claims(T, [{"claim": "x", "quote": "money buys time, and time", "sentence_ids": [0]}])
        self.assertEqual(r["accepted"][0]["sentence_ids"], [2])
        self.assertTrue(r["accepted"][0]["relocated"])

    def test_short_quote_is_kept_when_it_is_a_whole_sentence(self):
        t = {"sentences": [{"i": 0, "start": 0.0, "text": "Nobody really knows."},
                           {"i": 1, "start": 1.0, "text": "It is what it is, I guess."}]}
        r = verify_claims(t, [{"claim": "Nobody really knows.", "quote": "Nobody really knows.", "sentence_ids": [0]}])
        self.assertEqual(len(r["accepted"]), 1)
        # a short fragment of a longer sentence is still too little to stand alone
        r = verify_claims(t, [{"claim": "x", "quote": "I guess", "sentence_ids": [1]}])
        self.assertEqual(r["accepted"], [])

    def test_duplicate_is_rejected(self):
        c = {"claim": "x", "quote": "money buys time, and time", "sentence_ids": [2]}
        r = verify_claims(T, [c, dict(c)])
        self.assertEqual(len(r["accepted"]), 1)
        self.assertEqual(r["rejected"][0]["reason"], "duplicate of an accepted claim")

    def test_coverage_counts_claims_filler_and_gaps(self):
        r = verify_claims(T, [{"claim": "x", "quote": "money buys time, and time", "sentence_ids": [2]}])
        cov = coverage(T, r["accepted"], [{"i": 0, "why": "greeting"}, {"i": 3, "why": "sign-off"}])
        self.assertEqual((cov["covered_by_claims"], cov["marked_filler"], cov["unaccounted"]), (1, 2, 1))
        self.assertEqual(cov["unaccounted_ids"], [1])

    def test_support_score_flags_drift(self):
        self.assertEqual(support_score("Money buys time", "But money buys time"), 1.0)
        self.assertLess(support_score("Capitalism destroys families", "But money buys time"), 0.5)


if __name__ == "__main__":
    unittest.main()
