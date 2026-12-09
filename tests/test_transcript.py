import unittest

from mindledger.transcript import parse_vtt, to_sentences

# Shape copied from a real YouTube automatic-caption file: the first cue has a line
# holding a single space above the line being typed, and every line repeats once
# in a 10 ms "settled" cue.
SP = " "  # a line holding one space; built explicitly so editors cannot strip it
ROLLING = "\n".join([
    'WEBVTT',
    'Kind: captions',
    'Language: en',
    '',
    '00:00:00.162 --> 00:00:01.307 align:start position:0%',
    SP,
    'The <00:00:00.342><c>truth </c><00:00:00.522><c>is, </c><00:00:00.702><c>no </c><00:00:00.882><c>matter</c>',
    '',
    '00:00:01.307 --> 00:00:01.339 align:start position:0%',
    'The truth is, no matter',
    SP,
    '',
    '00:00:01.339 --> 00:00:02.357 align:start position:0%',
    'The truth is, no matter',
    'what <00:00:01.561><c>I </c><00:00:01.783><c>say.</c>',
    '',
    '00:00:02.357 --> 00:00:02.389 align:start position:0%',
    'what I say.',
    SP,
    '',
    '00:00:02.389 --> 00:00:03.439 align:start position:0%',
    'what I say.',
    'Even <00:00:02.787><c>so.</c>',
    '',
])

MANUAL = """WEBVTT

00:00:01.000 --> 00:00:03.000
Hello there.

00:00:03.000 --> 00:00:05.000
This is a test.
"""


class ParseVttTest(unittest.TestCase):
    def test_first_line_is_kept(self):
        text = " ".join(w.text for w in parse_vtt(ROLLING))
        self.assertTrue(text.startswith("The truth is,"), text)

    def test_rolling_lines_are_not_doubled(self):
        text = " ".join(w.text for w in parse_vtt(ROLLING))
        self.assertEqual(text, "The truth is, no matter what I say. Even so.")

    def test_word_times_come_from_inline_tags(self):
        words = parse_vtt(ROLLING)
        self.assertAlmostEqual(words[0].start, 0.162)
        self.assertAlmostEqual(words[1].start, 0.342)

    def test_manual_subtitles(self):
        text = " ".join(w.text for w in parse_vtt(MANUAL))
        self.assertEqual(text, "Hello there. This is a test.")

    def test_sentences(self):
        s = to_sentences(parse_vtt(ROLLING))
        self.assertEqual([x["text"] for x in s], ["The truth is, no matter what I say.", "Even so."])
        self.assertEqual([x["i"] for x in s], [0, 1])


if __name__ == "__main__":
    unittest.main()
