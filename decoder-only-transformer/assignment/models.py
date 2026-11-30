"""Manual Transformer models for both interpretations of the assignment handout.

Attention uses explicit projections, scaled dot products, masks, softmax, and
value mixing. No nn.Transformer or nn.MultiheadAttention wrappers are used.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn


def _keep(vectors: Tensor, mask: Tensor) -> Tensor:
    return vectors * mask.unsqueeze(-1).to(vectors.dtype)


def _mask_for(ids: Tensor, mask: Tensor | None, pad_id: int) -> Tensor:
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("Token IDs must have shape (batch, nonempty sequence).")
    if mask is None:
        return ids.ne(pad_id)
    if mask.shape != ids.shape:
        raise ValueError("An attention mask must have the same shape as its token IDs.")
    return mask.to(device=ids.device, dtype=torch.bool)


class SinusoidalPositions(nn.Module):
    """Fixed absolute positions, with a cached table and a longer-sequence fallback."""

    def __init__(self, embedding_dim: int, max_positions: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "table", self._make(max(1, max_positions), torch.device("cpu")), persistent=False
        )

    def _make(self, length: int, device: torch.device) -> Tensor:
        positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, self.embedding_dim, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / self.embedding_dim)
        )
        angles = positions * frequencies
        table = torch.zeros(length, self.embedding_dim, device=device, dtype=torch.float32)
        table[:, 0::2] = torch.sin(angles)
        table[:, 1::2] = torch.cos(angles[:, : self.embedding_dim // 2])
        return table

    def forward(self, vectors: Tensor) -> Tensor:
        length = vectors.shape[1]
        positions = self.table[:length]
        if length > self.table.shape[0]:
            positions = self._make(length, vectors.device)
        return vectors + positions.to(device=vectors.device, dtype=vectors.dtype).unsqueeze(0)


class ManualMultiHeadAttention(nn.Module):
    """Self- or cross-attention with True-valid masks and safe fully masked rows."""

    def __init__(self, embedding_dim: int, num_heads: int, dropout: float):
        super().__init__()
        if num_heads <= 0 or embedding_dim % num_heads:
            raise ValueError("num_heads must be positive and divide embedding_dim evenly.")
        self.num_heads = num_heads
        self.head_width = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.output = nn.Linear(embedding_dim, embedding_dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query_vectors: Tensor,
        key_value_vectors: Tensor,
        query_mask: Tensor,
        key_mask: Tensor,
        causal: bool = False,
    ) -> Tensor:
        batch_size, query_length, embedding_dim = query_vectors.shape
        key_length = key_value_vectors.shape[1]
        queries = self.query(query_vectors).reshape(
            batch_size, query_length, self.num_heads, self.head_width
        ).transpose(1, 2)
        keys = self.key(key_value_vectors).reshape(
            batch_size, key_length, self.num_heads, self.head_width
        ).transpose(1, 2)
        values = self.value(key_value_vectors).reshape(
            batch_size, key_length, self.num_heads, self.head_width
        ).transpose(1, 2)

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_width)
        allowed = query_mask[:, None, :, None] & key_mask[:, None, None, :]
        if causal:
            query_positions = torch.arange(query_length, device=scores.device).unsqueeze(1)
            key_positions = torch.arange(key_length, device=scores.device).unsqueeze(0)
            allowed = allowed & (key_positions <= query_positions).unsqueeze(0).unsqueeze(0)

        # A finite minimum, followed by an explicit mask, makes fully masked rows
        # exactly zero rather than softmax([-inf, ...]) producing NaNs.
        stable_scores = scores.float().masked_fill(~allowed, torch.finfo(torch.float32).min)
        weights = torch.softmax(stable_scores, dim=-1) * allowed.to(torch.float32)
        weights = self.attention_dropout(weights).to(values.dtype)
        mixed = weights @ values
        concatenated = mixed.transpose(1, 2).reshape(batch_size, query_length, embedding_dim)
        row_has_keys = allowed.any(dim=-1).squeeze(1)
        return _keep(self.output(concatenated), row_has_keys)


class FeedForward(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.expand = nn.Linear(embedding_dim, hidden_dim)
        self.project = nn.Linear(hidden_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, vectors: Tensor) -> Tensor:
        return self.project(self.dropout(torch.relu(self.expand(vectors))))


class SelfAttentionBlock(nn.Module):
    """A post-norm encoder block or causal decoder-only block."""

    def __init__(self, embedding_dim: int, num_heads: int, hidden_dim: int,
                 dropout: float, causal: bool):
        super().__init__()
        self.causal = causal
        self.attention = ManualMultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, vectors: Tensor, mask: Tensor) -> Tensor:
        update = self.attention(vectors, vectors, mask, mask, causal=self.causal)
        state = _keep(self.norm1(vectors + self.dropout(update)), mask)
        update = _keep(self.feed_forward(state), mask)
        return _keep(self.norm2(state + self.dropout(update)), mask)


class CrossAttentionDecoderBlock(nn.Module):
    """A post-norm decoder block with causal self-attention and encoder cross-attention."""

    def __init__(self, embedding_dim: int, num_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.self_attention = ManualMultiHeadAttention(embedding_dim, num_heads, dropout)
        self.cross_attention = ManualMultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, vectors: Tensor, decoder_mask: Tensor,
                memory: Tensor, source_mask: Tensor) -> Tensor:
        update = self.self_attention(vectors, vectors, decoder_mask, decoder_mask, causal=True)
        state = _keep(self.norm1(vectors + self.dropout(update)), decoder_mask)
        update = self.cross_attention(state, memory, decoder_mask, source_mask)
        state = _keep(self.norm2(state + self.dropout(update)), decoder_mask)
        update = _keep(self.feed_forward(state), decoder_mask)
        return _keep(self.norm3(state + self.dropout(update)), decoder_mask)


def _greedy_continuations(
    initial_ids: Tensor,
    initial_mask: Tensor,
    logits_for: Callable[[Tensor, Tensor], Tensor],
    max_new_tokens: int,
    eos_id: int,
    bos_id: int,
    pad_id: int,
    suppressed_ids: set[int],
) -> list[list[int]]:
    """Append each next token immediately after that row's last real token.

    Compaction and per-row insertion avoid gaps when prompt lengths differ.
    Returned continuations exclude both the initial prefix and the stopping EOS.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")
    batch_size = initial_ids.shape[0]
    results: list[list[int]] = [[] for _ in range(batch_size)]
    if batch_size == 0 or max_new_tokens == 0:
        return results
    prefixes = [row[mask].tolist() for row, mask in zip(initial_ids, initial_mask)]
    prefixes = [prefix or [bos_id] for prefix in prefixes]
    lengths = torch.tensor([len(prefix) for prefix in prefixes], device=initial_ids.device)
    capacity = int(lengths.max().item()) + max_new_tokens
    tokens = torch.full(
        (batch_size, capacity), pad_id, device=initial_ids.device, dtype=torch.long
    )
    valid = torch.zeros_like(tokens, dtype=torch.bool)
    for row, prefix in enumerate(prefixes):
        length = len(prefix)
        tokens[row, :length] = torch.tensor(prefix, device=tokens.device, dtype=torch.long)
        valid[row, :length] = True
    rows = torch.arange(batch_size, device=tokens.device)
    finished = torch.zeros(batch_size, device=tokens.device, dtype=torch.bool)

    for _ in range(max_new_tokens):
        width = int(lengths.max().item())
        logits = logits_for(tokens[:, :width], valid[:, :width])
        next_logits = logits[rows, lengths - 1].clone()
        if not (0 <= eos_id < next_logits.shape[-1]):
            raise ValueError("eos_id must be a vocabulary ID.")
        blocked = sorted(token_id for token_id in suppressed_ids
                         if 0 <= token_id < next_logits.shape[-1])
        if blocked:
            next_logits[:, blocked] = float("-inf")
        active = ~finished
        if not torch.isfinite(next_logits[active]).any(dim=-1).all().item():
            raise RuntimeError("Generation has no finite, allowed next-token candidate.")
        next_ids = next_logits.argmax(dim=-1)

        # Write at each row's real length, rather than after the batch's padded width.
        active_rows = rows[active]
        tokens[active_rows, lengths[active]] = next_ids[active]
        valid[active_rows, lengths[active]] = True
        lengths[active] += 1
        for row, (is_active, token_id) in enumerate(zip(active.tolist(), next_ids.tolist())):
            if is_active and token_id != eos_id:
                results[row].append(token_id)
        finished = finished | (active & next_ids.eq(eos_id))
        if finished.all().item():
            break
    return results


class _TransformerBase(nn.Module):
    def __init__(self, cfg, vocab, depth: int):
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be positive.")
        self.embedding_dim = int(cfg.embedding_dim)
        self.num_heads = int(cfg.num_heads)
        self.hidden_dim = int(cfg.hidden_dim)
        self.dropout_probability = float(cfg.dropout)
        if self.embedding_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("Embedding and hidden dimensions must be positive.")
        if self.num_heads <= 0 or self.embedding_dim % self.num_heads:
            raise ValueError("num_heads must be positive and divide embedding_dim evenly.")
        self.depth = int(depth)
        self.vocab_size = len(vocab)
        self.pad_id = int(vocab.pad_id)
        self.bos_id = int(vocab.bos_id)
        self.eos_id = int(vocab.eos_id)
        self.answer_id = int(vocab.answer_id)
        self.unk_id = int(vocab.unk_id)
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim, padding_idx=self.pad_id)
        max_positions = int(cfg.max_source_tokens) + int(cfg.max_answer_tokens) + 8
        self.positions = SinusoidalPositions(self.embedding_dim, max_positions)
        self.embedding_dropout = nn.Dropout(self.dropout_probability)
        self.lm_head = nn.Linear(self.embedding_dim, self.vocab_size)

    def _embed(self, ids: Tensor, mask: Tensor) -> Tensor:
        vectors = self.embedding(ids) * math.sqrt(self.embedding_dim)
        return _keep(self.embedding_dropout(self.positions(vectors)), mask)

    def _initialize(self):
        # Scale the initial embedding rows so sqrt(d_model) scaling leaves unit-size inputs.
        def initialize(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.embedding_dim ** -0.5)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        self.apply(initialize)

    def _generation_ids(self, eos_id, bos_id, pad_id):
        eos = self.eos_id if eos_id is None else int(eos_id)
        bos = self.bos_id if bos_id is None else int(bos_id)
        pad = self.pad_id if pad_id is None else int(pad_id)
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in (eos, bos, pad)):
            raise ValueError("Generation special IDs must be vocabulary entries.")
        suppressed = {self.pad_id, self.bos_id, self.answer_id, pad, bos}
        if eos in suppressed:
            raise ValueError("EOS must differ from PAD, BOS, and the answer marker.")
        return eos, bos, pad, suppressed


class DecoderOnlyTransformer(_TransformerBase):
    architecture = "decoder_only"

    def __init__(self, cfg, vocab, depth: int):
        super().__init__(cfg, vocab, depth)
        self.blocks = nn.ModuleList([
            SelfAttentionBlock(self.embedding_dim, self.num_heads, self.hidden_dim,
                               self.dropout_probability, causal=True)
            for _ in range(self.depth)
        ])
        self._initialize()

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None,
                decoder_input_ids: Tensor | None = None,
                decoder_attention_mask: Tensor | None = None) -> Tensor:
        mask = _mask_for(input_ids, attention_mask, self.pad_id)
        vectors = self._embed(input_ids, mask)
        for block in self.blocks:
            vectors = block(vectors, mask)
        return self.lm_head(vectors)

    @torch.inference_mode()
    def generate(self, input_ids: Tensor, attention_mask: Tensor | None,
                 max_new_tokens: int, eos_id=None, bos_id=None, pad_id=None) -> list[list[int]]:
        """Greedy answer continuations; callers should put the model in eval mode."""
        mask = _mask_for(input_ids, attention_mask, self.pad_id)
        eos, bos, pad, suppressed = self._generation_ids(eos_id, bos_id, pad_id)
        return _greedy_continuations(
            input_ids, mask, self.forward, int(max_new_tokens), eos, bos, pad, suppressed
        )


class EncoderDecoderTransformer(_TransformerBase):
    architecture = "encoder_decoder"

    def __init__(self, cfg, vocab, depth: int):
        super().__init__(cfg, vocab, depth)
        self.encoder_layers = nn.ModuleList([
            SelfAttentionBlock(self.embedding_dim, self.num_heads, self.hidden_dim,
                               self.dropout_probability, causal=False)
            for _ in range(self.depth)
        ])
        self.decoder_layers = nn.ModuleList([
            CrossAttentionDecoderBlock(self.embedding_dim, self.num_heads, self.hidden_dim,
                                       self.dropout_probability)
            for _ in range(self.depth)
        ])
        self._initialize()

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
        mask = _mask_for(input_ids, attention_mask, self.pad_id)
        memory = self._embed(input_ids, mask)
        for layer in self.encoder_layers:
            memory = layer(memory, mask)
        return memory

    def decode(self, decoder_input_ids: Tensor, decoder_attention_mask: Tensor | None,
               memory: Tensor, source_attention_mask: Tensor) -> Tensor:
        mask = _mask_for(decoder_input_ids, decoder_attention_mask, self.pad_id)
        vectors = self._embed(decoder_input_ids, mask)
        for layer in self.decoder_layers:
            vectors = layer(vectors, mask, memory, source_attention_mask)
        return self.lm_head(vectors)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None,
                decoder_input_ids: Tensor | None = None,
                decoder_attention_mask: Tensor | None = None) -> Tensor:
        if decoder_input_ids is None:
            raise ValueError("Encoder-decoder forward requires teacher-forced decoder_input_ids.")
        source_mask = _mask_for(input_ids, attention_mask, self.pad_id)
        memory = self.encode(input_ids, source_mask)
        return self.decode(decoder_input_ids, decoder_attention_mask, memory, source_mask)

    @torch.inference_mode()
    def generate(self, input_ids: Tensor, attention_mask: Tensor | None,
                 max_new_tokens: int, eos_id=None, bos_id=None, pad_id=None) -> list[list[int]]:
        """Encode the source once, then greedily decode from BOS until EOS or the limit."""
        source_mask = _mask_for(input_ids, attention_mask, self.pad_id)
        eos, bos, pad, suppressed = self._generation_ids(eos_id, bos_id, pad_id)
        if int(max_new_tokens) < 0:
            raise ValueError("max_new_tokens must be nonnegative.")
        if input_ids.shape[0] == 0 or int(max_new_tokens) == 0:
            return [[] for _ in range(input_ids.shape[0])]
        memory = self.encode(input_ids, source_mask)
        initial_ids = torch.full(
            (input_ids.shape[0], 1), bos, device=input_ids.device, dtype=torch.long
        )
        initial_mask = torch.ones_like(initial_ids, dtype=torch.bool)

        def decode_logits(ids, mask):
            return self.decode(ids, mask, memory, source_mask)

        return _greedy_continuations(
            initial_ids, initial_mask, decode_logits, int(max_new_tokens), eos, bos, pad, suppressed
        )


def build_model(cfg, vocab, architecture: str, depth: int) -> nn.Module:
    """Create either a depth-N causal stack or N encoder plus N decoder blocks."""
    if architecture == "decoder_only":
        return DecoderOnlyTransformer(cfg, vocab, depth)
    if architecture == "encoder_decoder":
        return EncoderDecoderTransformer(cfg, vocab, depth)
    raise ValueError(f"Unknown architecture {architecture!r}; use decoder_only or encoder_decoder.")
