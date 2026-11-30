"""Behavior checks for masking, cross-attention, and batched greedy generation."""

import unittest

import torch

from assignment.config import ExperimentConfig
from assignment.data import Vocabulary
from assignment.models import _greedy_continuations, build_model


class TransformerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep these small CPU checks bounded while the actual GPU experiments run.
        torch.set_num_threads(2)
        cls.cfg = ExperimentConfig(
            embedding_dim=256, num_heads=8, hidden_dim=1024, dropout=0.0,
            max_source_tokens=16, max_answer_tokens=8,
        )
        cls.vocab = Vocabulary([
            "<unk>", "<pad>", "<bos>", "<eos>", "<answer>",
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta",
        ])

    def model(self, architecture, depth=1):
        torch.manual_seed(1234)
        return build_model(self.cfg, self.vocab, architecture, depth).cpu().eval()

    def sources(self):
        ids = torch.tensor([[2, 5, 6, 3], [2, 7, 1, 1]])
        return ids, ids.ne(self.vocab.pad_id)

    def decoder_inputs(self):
        ids = torch.tensor([[2, 8, 10], [2, 7, 1]])
        return ids, ids.ne(self.vocab.pad_id)

    def test_decoder_only_cannot_read_later_tokens(self):
        model = self.model("decoder_only")
        ids = torch.tensor([[2, 5, 6, 8]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        changed = ids.clone()
        changed[0, 3] = 9
        with torch.no_grad():
            before = model(ids, mask)
            after = model(changed, mask)
        torch.testing.assert_close(before[:, :3], after[:, :3], rtol=1e-5, atol=1e-6)

    def test_encoder_decoder_causal_decoder_and_source_dependency(self):
        model = self.model("encoder_decoder")
        sources, source_mask = self.sources()
        decoder, decoder_mask = self.decoder_inputs()
        changed_decoder = decoder.clone()
        changed_decoder[0, 2] = 9
        changed_source = sources.clone()
        changed_source[0, 1] = 11
        with torch.no_grad():
            before = model(sources, source_mask, decoder, decoder_mask)
            later_changed = model(sources, source_mask, changed_decoder, decoder_mask)
            support_changed = model(changed_source, source_mask, decoder, decoder_mask)
        torch.testing.assert_close(before[:, :2], later_changed[:, :2], rtol=1e-5, atol=1e-6)
        self.assertGreater((before[0] - support_changed[0]).abs().max().item(), 1e-5)

    def test_padding_does_not_change_real_position_logits(self):
        sources, source_mask = self.sources()
        decoder, decoder_mask = self.decoder_inputs()
        for architecture in ("decoder_only", "encoder_decoder"):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = self.model(architecture)
                if architecture == "decoder_only":
                    batched = model(sources, source_mask)[1, :2]
                    single = model(sources[1:2, :2], source_mask[1:2, :2])[0]
                else:
                    batched = model(sources, source_mask, decoder, decoder_mask)[1, :2]
                    single = model(sources[1:2, :2], source_mask[1:2, :2],
                                   decoder[1:2, :2], decoder_mask[1:2, :2])[0]
                torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-6)

    def test_fully_masked_rows_are_finite(self):
        sources = torch.full((2, 4), self.vocab.pad_id)
        source_mask = torch.zeros_like(sources, dtype=torch.bool)
        decoder, decoder_mask = self.decoder_inputs()
        for architecture in ("decoder_only", "encoder_decoder"):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = self.model(architecture)
                if architecture == "decoder_only":
                    logits = model(sources, source_mask)
                else:
                    logits = model(sources, source_mask, decoder, decoder_mask)
                    padded_decoder = torch.full_like(decoder, self.vocab.pad_id)
                    padded_mask = torch.zeros_like(decoder, dtype=torch.bool)
                    padded_logits = model(sources, source_mask, padded_decoder, padded_mask)
                    self.assertTrue(torch.isfinite(padded_logits).all().item())
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_depth_layers_do_not_share_parameters(self):
        for architecture in ("decoder_only", "encoder_decoder"):
            with self.subTest(architecture=architecture):
                model = self.model(architecture, depth=2)
                groups = [model.blocks] if architecture == "decoder_only" else [
                    model.encoder_layers, model.decoder_layers,
                ]
                for layers in groups:
                    first = {id(parameter) for parameter in layers[0].parameters()}
                    second = {id(parameter) for parameter in layers[1].parameters()}
                    self.assertFalse(first & second)
                if architecture == "encoder_decoder":
                    decoder = model.decoder_layers[0]
                    self.assertIsNot(decoder.norm1, decoder.norm2)
                    self.assertIsNot(decoder.norm2, decoder.norm3)

    def test_batched_generation_matches_individual_prompts(self):
        sources, mask = self.sources()
        for architecture in ("decoder_only", "encoder_decoder"):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = self.model(architecture)
                # Ensure several real appends occur, exercising unequal prefix lengths.
                model.lm_head.bias[self.vocab.eos_id] = -1000.0
                batched = model.generate(sources, mask, max_new_tokens=4)
                single = []
                for row, row_mask in zip(sources, mask):
                    compact = row[row_mask].unsqueeze(0)
                    compact_mask = torch.ones_like(compact, dtype=torch.bool)
                    single.append(model.generate(compact, compact_mask, max_new_tokens=4)[0])
                self.assertEqual(batched, single)
                blocked = {self.vocab.pad_id, self.vocab.bos_id, self.vocab.answer_id}
                for continuation in batched:
                    self.assertEqual(len(continuation), 4)
                    self.assertFalse(blocked & set(continuation))

    def test_eos_stops_generation_and_is_not_returned(self):
        sources, mask = self.sources()
        for architecture in ("decoder_only", "encoder_decoder"):
            with self.subTest(architecture=architecture), torch.no_grad():
                model = self.model(architecture)
                model.lm_head.weight.zero_()
                model.lm_head.bias.fill_(-10.0)
                model.lm_head.bias[self.vocab.eos_id] = 10.0
                self.assertEqual(model.generate(sources, mask, max_new_tokens=4), [[], []])
                self.assertEqual(model.generate(sources, mask, max_new_tokens=0), [[], []])

    def test_greedy_insertion_has_no_padding_gaps(self):
        prefixes = torch.tensor([[2, 5, 6], [2, 7, 1]])
        masks = prefixes.ne(self.vocab.pad_id)

        def deterministic_logits(ids, valid):
            # Verify every intermediate row remains a contiguous real-token prefix.
            for row_mask in valid:
                length = int(row_mask.sum().item())
                self.assertTrue(row_mask[:length].all().item())
                self.assertFalse(row_mask[length:].any().item())
            logits = torch.full((*ids.shape, len(self.vocab)), -100.0)
            next_ids = 5 + ((ids - 5 + 1) % 7)
            logits.scatter_(-1, next_ids.unsqueeze(-1), 100.0)
            return logits

        generated = _greedy_continuations(
            prefixes, masks, deterministic_logits, 3,
            eos_id=3, bos_id=2, pad_id=1, suppressed_ids={1, 2, 4},
        )
        self.assertEqual(generated, [[7, 8, 9], [8, 9, 10]])

    def test_finished_rows_stop_independently(self):
        prefixes = torch.tensor([[2, 6], [2, 7]])
        masks = torch.ones_like(prefixes, dtype=torch.bool)

        def deterministic_logits(ids, valid):
            logits = torch.full((*ids.shape, len(self.vocab)), -100.0)
            next_ids = torch.where(ids.eq(7), 3, 7)
            logits.scatter_(-1, next_ids.unsqueeze(-1), 100.0)
            return logits

        generated = _greedy_continuations(
            prefixes, masks, deterministic_logits, 4,
            eos_id=3, bos_id=2, pad_id=1, suppressed_ids={1, 2, 4},
        )
        self.assertEqual(generated, [[7], []])


if __name__ == "__main__":
    unittest.main()
