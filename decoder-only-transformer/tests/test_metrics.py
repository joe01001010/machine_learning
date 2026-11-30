import unittest

from assignment.data import Vocabulary
from assignment.metrics import exact_match, rouge_l, score_predictions


class MetricTests(unittest.TestCase):
    def test_article_case_normalization(self):
        self.assertEqual(exact_match("The MITOCHONDRION.", "mitochondrion"), 1.0)

    def test_tokenized_punctuation_is_fair(self):
        for gold, tokenized in (("fight-or-flight", "fight - or - flight"),
                                ("Darwin's", "Darwin ' s"), ("DNA/RNA", "DNA / RNA"),
                                ("1.5", "1 . 5")):
            with self.subTest(gold=gold):
                self.assertEqual(exact_match(tokenized, gold), 1.0)
                vocab = Vocabulary.from_records([{"question": "What?", "support": gold,
                                                   "correct_answer": gold}])
                self.assertEqual(exact_match(vocab.decode(vocab.encode(gold)), gold), 1.0)

    def test_rouge_l_order_and_fraction(self):
        self.assertAlmostEqual(rouge_l("foo baz", "foo bar baz"), 0.8)
        self.assertLess(rouge_l("baz bar foo", "foo bar baz"), 1.0)

    def test_aggregate_uses_all_rows_including_failures(self):
        result = score_predictions([{"prediction": "right", "correct_answer": "right"},
                                    {"prediction": "", "correct_answer": "right"}])
        self.assertEqual(result["exact_match"], 0.5)
        self.assertEqual(result["count"], 2)


if __name__ == "__main__":
    unittest.main()
