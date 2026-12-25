"""Trust fixes of 25 Dec 2026: names like C++ and AI can be searched, languages other than
English pass the quote check, and nothing is called "verified" when only its quote was checked."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from mindledger.ask import BM25, report, tokens, word_counts
from mindledger.handoff import __file__ as HANDOFF_FILE
from mindledger.render import render
from mindledger.transcript import Word, to_sentences
from mindledger.verify import TranscriptIndex, normalize, support_score, verify_claims

ROOT = Path(HANDOFF_FILE).resolve().parent.parent


def judge(sentence, quote, claim="x"):
    t = {"sentences": [{"i": 0, "start": 0.0, "text": sentence}]}
    return verify_claims(t, [{"claim": claim, "quote": quote, "sentence_ids": [0]}])


class TestSearchNames(unittest.TestCase):
    def test_short_and_symbol_names_survive(self):
        for name in ("C++", "C#", "AI", "Go", "C"):
            self.assertTrue(set(tokens(name)), name)
            self.assertTrue(set(tokens(name)) <= set(tokens(f"What does he think about {name}?")), name)

    def test_cpp_c_and_csharp_are_three_different_words(self):
        self.assertEqual(len({tuple(tokens(n)) for n in ("C++", "C#", "C")}), 3)
        self.assertEqual(tokens("c plus plus"), tokens("C++"))
        self.assertEqual(tokens("C++11")[0], tokens("C++")[0])

    def test_bm25_finds_only_the_cpp_claim(self):
        bm = BM25({"a": "C++ is easy to get wrong", "b": "C is small", "c": "I had tea"})
        self.assertEqual(bm.top("C++", 5), ["a"])

    def test_asking_words_do_not_drown_the_topic(self):
        bm = BM25({"a": "I think I think I think so", "b": "AI is a vague word"})
        self.assertEqual(bm.top("What does he think about AI?", 5), ["b"])

    def test_question_of_only_asking_words_still_searches(self):
        bm = BM25({"a": "I think slowly", "b": "tea"})
        self.assertEqual(bm.top("What does he think?", 5), ["a"])

    def test_word_check_counts_short_names_as_whole_words(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "transcripts").mkdir()
            texts = ["AI is here.", "I aim high in the air.", "I like C++.", "C is fine."]
            (Path(d) / "transcripts" / "a.json").write_text(
                json.dumps({"sentences": [{"i": i, "start": i, "text": x} for i, x in enumerate(texts)]}))
            _, counts = word_counts("AI?", ["C++", "C"], Path(d))
        self.assertEqual(list(counts.values()), [1, 1, 1])


class TestLanguages(unittest.TestCase):
    REAL = {
        "Arabic": "أنا أحب البرمجة كثيرا في الصباح",
        "Russian": "Я очень люблю программировать по утрам",
        "French": "Je préfère écrire du code très simple",
        "Hindi": "मुझे सुबह प्रोग्राम लिखना बहुत पसंद है",
        "Chinese": "我非常喜欢在早上写程序",
        "Japanese": "私は朝にプログラムを書くのが好きです",
    }

    def test_real_quote_is_kept_and_changed_quote_is_rejected(self):
        for lang, s in self.REAL.items():
            with self.subTest(lang):
                self.assertEqual(len(judge(s, s)["accepted"]), 1)
                changed = s[:-3] + "كلب" if lang == "Arabic" else s[:-2] + "ж"
                self.assertEqual(judge(s, changed)["accepted"], [])

    def test_a_different_accent_is_a_different_word(self):
        self.assertEqual(judge("il a pêché toute la journée hier", "il a péché toute la journée hier")["accepted"], [])

    def test_optional_arabic_vowel_marks_are_ignored(self):
        self.assertEqual(normalize("أَنَا أُحِبُّ"), normalize("أنا أحب"))

    def test_search_works_in_arabic_and_chinese(self):
        bm = BM25({"a": self.REAL["Arabic"], "b": self.REAL["Chinese"], "c": "tea"})
        self.assertEqual(bm.top("البرمجة", 5), ["a"])
        self.assertEqual(bm.top("程序", 5), ["b"])

    def test_wording_score_is_not_a_free_pass_in_other_languages(self):
        self.assertLess(support_score("他讨厌喝茶", self.REAL["Chinese"]), 0.5)
        self.assertLess(support_score("يكره الشاي", self.REAL["Arabic"]), 0.5)

    def test_sentences_end_at_arabic_and_chinese_marks(self):
        for text in ("كيف حالك؟ أنا بخير", "你好。 再见", "ठीक है। चलो"):
            self.assertEqual(len(to_sentences([Word(w, 0.0) for w in text.split()])), 2, text)


class TestWholeWords(unittest.TestCase):
    def test_quote_may_not_start_or_end_inside_a_word(self):
        self.assertEqual(judge("my heart is in this work", "art is in this work")["accepted"], [])
        self.assertEqual(judge("we can plan together tomorrow", "we can plan to")["accepted"], [])

    def test_cpp_is_not_accepted_as_c(self):
        self.assertEqual(judge("I would always pick C++ over other languages",
                               "I would always pick C over other languages")["accepted"], [])

    def test_a_later_whole_word_match_is_still_found(self):
        idx = TranscriptIndex([{"i": 0, "start": 0, "text": "heart is good"}, {"i": 1, "start": 1, "text": "art is good"}])
        self.assertEqual(idx.find("art is good"), [1])


class TestHonestWording(unittest.TestCase):
    def page(self):
        c = {"id": "v#0", "video_id": "v", "claim": "Tea is good.", "quote": "tea is good for you", "kind": "claim",
             "start": 1.0, "support": 1.0}
        cov = {"sentences": 1, "covered_by_claims": 1, "marked_filler": 0, "unaccounted": 0, "claim_coverage_pct": 100.0}
        v = {"video_id": "v", "title": "T", "url": "u", "upload_date": "20260101", "coverage": cov, "rejected": [], "claims": [c]}
        tree = {"themes": [{"name": "A", "subthemes": [{"name": "B", "groups": [{"label": "C", "ids": ["v#0"]}]}]}]}
        return render(tree, [c], [v], [], "@x")

    def test_map_page_says_what_was_checked(self):
        page = self.page()
        self.assertNotRegex(page.lower(), r"\bverified\b")
        self.assertIn("The meaning of the claim line is not checked", page)

    def test_answer_says_what_was_checked(self):
        c = {"id": "v#0", "upload_date": "20260101", "title": "T", "start": 1, "quote": "tea is good", "video_id": "v"}
        text = report("Tea?", {"kept": [{"id": "v#0", "why": ""}], "dropped": [], "dropped_summary": [],
                               "summary": [{"text": "Good.", "ids": ["v#0"]}]}, {"v#0": c}, 1, {})
        self.assertIn("meaning is not checked", text)

    def test_no_claim_is_called_verified_in_the_program_or_readme(self):
        files = [*(ROOT / "mindledger").glob("*.py"), *(ROOT / "mindledger").glob("*.html"), ROOT / "README.md"]
        bad = [f"{p.name}: {l.strip()[:80]}" for p in files for l in p.read_text().splitlines()
               if re.search(r"\bverified\b", l, re.I)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
