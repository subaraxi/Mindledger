"""Whisper segments -> transcript sentences. Uses stand-in objects shaped like
faster-whisper's Segment and Word, so these tests run without faster-whisper."""

import unittest
from types import SimpleNamespace as NS

from mindledger.asr import KIND, build_whisper_transcript, words_from_segments


def seg(start, text, words=None):
    return NS(start=start, text=text, words=[NS(word=w, start=s) for w, s in words] if words is not None else None)


# Real faster-whisper output keeps the leading space on each word.
SEGMENTS = [
    seg(0.0, " Truth be told.", [(" Truth", 0.0), (" be", 0.4), (" told.", 0.6)]),
    seg(1.5, " I like to regreen the desert", [(" I", 1.5), (" like", 1.7), (" to", 1.9),
                                               (" regreen", 2.0), (" the", 2.5), (" desert", 2.7)]),
    seg(3.0, " in Australia.", [(" in", 3.0), (" Australia", 3.2), (".", 3.6)]),
]


class TestWordsFromSegments(unittest.TestCase):
    def test_leading_spaces_stripped_and_times_kept(self):
        words = words_from_segments(SEGMENTS[:1])
        self.assertEqual([(w.text, w.start) for w in words], [("Truth", 0.0), ("be", 0.4), ("told.", 0.6)])

    def test_bare_punctuation_joins_previous_word(self):
        words = words_from_segments(SEGMENTS[2:])
        self.assertEqual([w.text for w in words], ["in", "Australia."])

    def test_empty_word_skipped(self):
        words = words_from_segments([seg(0.0, " a", [(" ", 0.0), (" a", 0.1)])])
        self.assertEqual([(w.text, w.start) for w in words], [("a", 0.1)])

    def test_two_tokens_in_one_word_are_split(self):
        words = words_from_segments([seg(0.0, " U. S.", [(" U. S.", 0.0)])])
        self.assertEqual([w.text for w in words], ["U.", "S."])

    def test_segment_without_word_timings_uses_segment_start(self):
        words = words_from_segments([seg(5.0, " no word times here")])
        self.assertEqual([(w.text, w.start) for w in words],
                         [("no", 5.0), ("word", 5.0), ("times", 5.0), ("here", 5.0)])


class TestBuildWhisperTranscript(unittest.TestCase):
    def test_sentences_cross_segment_boundaries(self):
        t = build_whisper_transcript("vid1", SEGMENTS, {"title": "T", "upload_date": "20261202", "duration": 4})
        self.assertEqual(t["sentences"], [
            {"i": 0, "start": 0.0, "text": "Truth be told."},
            {"i": 1, "start": 1.5, "text": "I like to regreen the desert in Australia."},
        ])

    def test_same_keys_as_caption_transcript(self):
        t = build_whisper_transcript("vid1", SEGMENTS, {"title": "T", "upload_date": "20261202", "duration": 4})
        self.assertEqual(set(t), {"video_id", "title", "upload_date", "duration", "url", "subtitle_file",
                                  "subtitle_kind", "word_count", "sentences"})
        self.assertEqual(t["subtitle_kind"], KIND)
        self.assertEqual(t["subtitle_kind"], "whisper-large-v3")
        self.assertEqual(t["word_count"], 11)
        self.assertEqual(t["url"], "https://www.youtube.com/watch?v=vid1")

    def test_missing_info_falls_back_to_id(self):
        t = build_whisper_transcript("vid1", [], {})
        self.assertEqual((t["title"], t["sentences"], t["word_count"]), ("vid1", [], 0))


from mindledger.asr import collapse_loops, find_loops, loop_window, splice_words  # noqa: E402
from mindledger.transcript import Word  # noqa: E402


def sents(*pairs):
    return [{"i": n, "start": t, "text": x} for n, (t, x) in enumerate(pairs)]


class TestLoops(unittest.TestCase):
    def test_same_sentence_three_times_in_a_fifth_of_a_second_is_a_loop(self):
        # bwefTipzNZs, 3 Dec 2026: 8 words said 3 times between 298.0 s and 298.18 s
        s = sents((290.0, "Before."), (298.0, "He told me that he was a rich man."),
                  (298.0, "He told me that he was a rich man."), (298.18, "He told me that he was a rich man."),
                  (300.0, "After."))
        self.assertEqual(find_loops(s), [(1, 3)])

    def test_many_copies_is_a_loop_even_at_speaking_speed(self):
        # RYMjwZVLAT0: "Why?" 86 times over 24 s
        s = sents(*[(209.0 + 0.3 * k, "Why?") for k in range(86)])
        self.assertEqual(find_loops(s), [(0, 85)])

    def test_real_repetition_is_kept(self):
        # bwefTipzNZs: "Exactly." 3 times over 1.2 s; lc6SAUE4uDg: "Life is so fair." twice
        s = sents((58.72, "Exactly."), (59.46, "Exactly."), (59.88, "Exactly."),
                  (60.5, "Life is so fair."), (62.0, "Life is so fair."))
        self.assertEqual(find_loops(s), [])

    def test_case_and_punctuation_do_not_hide_a_loop(self):
        s = sents((1.0, "You're the bad guy."), (1.0, "you're the bad guy"), (1.0, "You're the bad guy!"))
        self.assertEqual(find_loops(s), [(0, 2)])

    def test_window_runs_from_sentence_before_to_sentence_after_and_is_at_least_10_s(self):
        s = sents((100.0, "Before."), (105.0, "Loop."), (105.0, "Loop."), (106.0, "After."), (112.0, "Later."))
        self.assertEqual(loop_window(s, 1, 2, audio_end=200.0), (100.0, 112.0))
        self.assertEqual(loop_window(s[1:3], 0, 1, audio_end=108.0), (0.0, 108.0))

    def test_splice_replaces_only_words_inside_the_window(self):
        words = [Word("a", 1.0), Word("loop", 5.0), Word("loop", 5.0), Word("b", 9.0)]
        out = splice_words(words, [Word("real", 5.2), Word("words", 5.6)], 4.0, 9.0)
        self.assertEqual([(w.text, w.start) for w in out], [("a", 1.0), ("real", 5.2), ("words", 5.6), ("b", 9.0)])

    def test_collapse_keeps_one_copy_and_renumbers(self):
        s = sents((0.0, "Start."), (1.0, "Why?"), (1.0, "Why?"), (1.0, "Why?"), (1.0, "Why?"), (1.0, "Why?"), (3.0, "End."))
        kept, removed = collapse_loops(s)
        self.assertEqual([(x["i"], x["text"]) for x in kept], [(0, "Start."), (1, "Why?"), (2, "End.")])
        self.assertEqual(removed, [{"start": 1.0, "text": "Why?", "copies_removed": 4}])


if __name__ == "__main__":
    unittest.main()
