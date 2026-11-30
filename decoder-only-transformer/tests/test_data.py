import tempfile
from pathlib import Path
import unittest

from assignment.config import ExperimentConfig
from assignment.data import Vocabulary, collate_examples, encode_prompt, encode_record, freeze_test_subset


class DataFlowTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": "train:0", "question": "What pulls?", "support": "Gravity pulls objects.",
                      "correct_answer": "gravity"},
                     {"id": "train:1", "question": "What grows?", "support": "Green plants grow.",
                      "correct_answer": "green plants"}]
        self.vocab = Vocabulary.from_records(self.rows)
        self.cfg = ExperimentConfig()

    def test_decoder_answer_boundary_and_padding(self):
        row = self.rows[1]
        sample = encode_record(row, self.vocab, self.cfg, "decoder_only")
        prefix = encode_prompt(row, self.vocab, self.cfg, "decoder_only")
        self.assertEqual(sample["input_ids"][len(prefix) - 1], self.vocab.answer_id)
        self.assertEqual(sample["labels"][:len(prefix) - 1], [-100] * (len(prefix) - 1))
        self.assertEqual(sample["labels"][len(prefix) - 1], self.vocab.encode("green")[0])
        self.assertEqual(sample["labels"][-1], self.vocab.eos_id)
        batch = collate_examples([sample, encode_record(self.rows[0], self.vocab, self.cfg, "decoder_only")], self.vocab.pad_id)
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertTrue((batch["labels"][~batch["attention_mask"]] == -100).all())

    def test_encoder_decoder_teacher_forcing(self):
        sample = encode_record(self.rows[1], self.vocab, self.cfg, "encoder_decoder")
        self.assertEqual(sample["decoder_input_ids"][0], self.vocab.bos_id)
        self.assertEqual(sample["decoder_input_ids"][1:], sample["labels"][:-1])
        self.assertEqual(sample["labels"][-1], self.vocab.eos_id)

    def test_train_only_unknown_and_roundtrip(self):
        self.assertEqual(self.vocab.encode("unseenword"), [self.vocab.unk_id])
        self.assertNotEqual(self.vocab.unk_id, self.vocab.pad_id)
        self.assertEqual(self.vocab.decode(self.vocab.encode("green plants") + [self.vocab.eos_id]), "green plants")

    def test_full_run_requires_assignment_depths_and_unsampled_splits(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(depths=[2]).validate()
        with self.assertRaises(ValueError):
            ExperimentConfig(test_limit=5).validate()
        ExperimentConfig().validate()
        ExperimentConfig().smoke().validate()

    def test_frozen_subset_is_stable(self):
        test_rows = [dict(self.rows[0], id=f"test:{i}") for i in range(110)]
        with tempfile.TemporaryDirectory() as folder:
            one, path = freeze_test_subset(test_rows, folder)
            two, _ = freeze_test_subset(test_rows, folder)
            self.assertEqual(one, two)
            self.assertEqual(len({row["id"] for row in one}), 100)
            self.assertTrue(Path(path).exists())
            changed = list(test_rows)
            changed[0] = dict(changed[0], question="changed")
            with self.assertRaises(ValueError):
                freeze_test_subset(changed, folder)


if __name__ == "__main__":
    unittest.main()
