"""Step 13: group causal attention, two residuals, two norms, and an FFN in one block."""

import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

import torch


def tokenize(text):
    """Use the same word/punctuation tokenizer as Step 3."""
    return re.findall(r"\w+|[^\w\s]", text)


def make_position_codes(sequence_length, embedding_dim, device):
    """Make the same fixed position vectors as Step 6 on the selected device."""
    positions = torch.arange(
        sequence_length, dtype=torch.float32, device=device
    ).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, embedding_dim, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / embedding_dim)
    )
    codes = torch.zeros(sequence_length, embedding_dim, dtype=torch.float32, device=device)
    codes[:, 0::2] = torch.sin(positions * frequencies)
    codes[:, 1::2] = torch.cos(positions * frequencies)
    return codes


def preview(vector):
    """Display only four numbers from a 256-number vector."""
    return [round(value, 4) for value in vector[:4].tolist()]


class CausalTransformerBlock(torch.nn.Module):
    """One post-norm causal self-attention block for nonempty, right-padded inputs."""

    def __init__(self, embedding_dim=256, num_heads=8, hidden_dim=1024):
        super().__init__()
        if num_heads <= 0 or embedding_dim % num_heads != 0:
            raise ValueError("num_heads must be positive and divide embedding_dim evenly.")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_width = embedding_dim // num_heads

        # The same trainable pieces from Steps 9 through 12, now owned by one module.
        self.query = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.key = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.attention_projection = torch.nn.Linear(embedding_dim, embedding_dim)
        self.norm1 = torch.nn.LayerNorm(embedding_dim)
        self.expand = torch.nn.Linear(embedding_dim, hidden_dim)
        self.project = torch.nn.Linear(hidden_dim, embedding_dim)
        self.norm2 = torch.nn.LayerNorm(embedding_dim)

    def _self_attention(self, input_vectors, token_mask):
        """Use the manual eight-head calculation and masks from Step 9."""
        batch_size, sequence_length, _ = input_vectors.shape
        queries = self.query(input_vectors).reshape(
            batch_size, sequence_length, self.num_heads, self.head_width
        ).transpose(1, 2)
        keys = self.key(input_vectors).reshape(
            batch_size, sequence_length, self.num_heads, self.head_width
        ).transpose(1, 2)
        values = self.value(input_vectors).reshape(
            batch_size, sequence_length, self.num_heads, self.head_width
        ).transpose(1, 2)

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_width)
        causal_allowed = torch.ones(
            sequence_length, sequence_length, dtype=torch.bool, device=input_vectors.device
        ).tril()
        allowed = causal_allowed.unsqueeze(0).unsqueeze(0) & token_mask[:, None, None, :]
        scores = scores.masked_fill(~allowed, float("-inf"))
        # Right padding and at least one real token keep every softmax row valid.
        weights = torch.softmax(scores, dim=-1)
        weights = weights * token_mask[:, None, :, None]
        head_outputs = weights @ values
        concatenated = head_outputs.transpose(1, 2).reshape(
            batch_size, sequence_length, self.embedding_dim
        )
        return self.attention_projection(concatenated) * token_mask.unsqueeze(-1)

    def forward(self, input_vectors, token_mask, return_stages=False):
        """Run the block; optionally return local stage tensors for this lesson's display."""
        keep = token_mask.unsqueeze(-1)

        # First sublayer: attention, residual addition, then its own LayerNorm.
        attention_update = self._self_attention(input_vectors, token_mask)
        residual1 = (input_vectors + attention_update) * keep
        attention_state = self.norm1(residual1) * keep

        # Second sublayer: feed-forward update, residual addition, then a SECOND norm.
        feed_forward_update = self.project(torch.relu(self.expand(attention_state))) * keep
        residual2 = (attention_state + feed_forward_update) * keep
        block_output = self.norm2(residual2) * keep

        if return_stages:
            stages = {
                "Input": input_vectors,
                "Attention update": attention_update,
                "First residual": residual1,
                "First LayerNorm": attention_state,
                "Feed-forward update": feed_forward_update,
                "Second residual": residual2,
                "Final LayerNorm": block_output,
            }
            return block_output, stages
        return block_output


def main():
    # Prefer the NVIDIA GPU when this PyTorch installation has working CUDA support.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    else:
        print("Running on CPU; CUDA is unavailable in this interpreter.")
    print()

    # Familiar setup: cached training data, the same vocabulary, and two padded answers.
    archive_path = Path(__file__).resolve().parent / "data" / "SciQ.zip"
    if not archive_path.exists():
        raise SystemExit("Run step_02_load_sciq.py first to download the dataset.")

    with ZipFile(archive_path) as archive:
        with archive.open("SciQ dataset-2 3/train.json") as training_file:
            train_examples = json.load(training_file)

    train_examples = [example for example in train_examples if example["support"].strip()]
    vocabulary_tokens = set()
    for training_example in train_examples:
        training_prompt = (
            f"question: {training_example['question']} "
            f"context: {training_example['support']}"
        )
        vocabulary_tokens.update(tokenize(training_prompt))
        vocabulary_tokens.update(tokenize(training_example["correct_answer"]))

    id_to_token = ["<unk>"] + sorted(vocabulary_tokens) + ["<pad>"]
    token_to_id = {token: token_id for token_id, token in enumerate(id_to_token)}
    unknown_id = token_to_id["<unk>"]
    pad_id = token_to_id["<pad>"]

    example_indices = [0, 2]
    answer_sequences = []
    for example_index in example_indices:
        answer = train_examples[example_index]["correct_answer"]
        tokens = tokenize(answer)
        answer_sequences.append([token_to_id.get(token, unknown_id) for token in tokens])

    batch_length = max(len(sequence) for sequence in answer_sequences)
    batch_ids = []
    batch_masks = []
    for sequence in answer_sequences:
        padding_count = batch_length - len(sequence)
        batch_ids.append(sequence + [pad_id] * padding_count)
        batch_masks.append([1] * len(sequence) + [0] * padding_count)

    token_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
    token_mask = torch.tensor(batch_masks, dtype=torch.bool, device=device)
    torch.manual_seed(42)
    embedding_dim = 256
    num_heads = 8
    hidden_dim = 1024
    embedding = torch.nn.Embedding(
        len(id_to_token), embedding_dim, padding_idx=pad_id
    ).to(device)

    # NEW: one module owns both sublayers, their residual additions, and separate norms.
    block = CausalTransformerBlock(embedding_dim, num_heads, hidden_dim).to(device)

    # Only inspect a forward pass here, so no training graph is needed.
    with torch.no_grad():
        embedded = embedding(token_ids)
        position_codes = make_position_codes(batch_length, embedding_dim, device)
        input_vectors = (embedded + position_codes.unsqueeze(0)) * token_mask.unsqueeze(-1)
        # An ordinary call is output = block(input_vectors, token_mask).
        # Request the intermediate stages only for this lesson's display.
        output, stages = block(input_vectors, token_mask, return_stages=True)

    print("ONE CAUSAL SELF-ATTENTION BLOCK: stage shapes")
    for name, vectors in stages.items():
        print(f"{name}: {tuple(vectors.shape)}")
    print()

    token_to_inspect = 0  # Try 1 to inspect the second real token in the first example.
    if not 0 <= token_to_inspect < len(answer_sequences[0]):
        raise ValueError("token_to_inspect must select a real token in the first example.")
    token_name = id_to_token[batch_ids[0][token_to_inspect]]
    print(f"TOKEN AT POSITION {token_to_inspect}: {token_name!r} (first four numbers)")
    for name in ("Input", "First LayerNorm", "Feed-forward update", "Final LayerNorm"):
        print(f"{name}: {preview(stages[name][0, token_to_inspect])}")
    final_vector = output[0, token_to_inspect]
    print(f"Final vector over all 256 numbers: mean={final_vector.mean().item():.6f}, "
          f"population std={final_vector.std(correction=0).item():.6f}")
    print()

    print("Input and output shapes match:", input_vectors.shape == output.shape)
    print("Padded block outputs all zero:", torch.all(output[~token_mask] == 0).item())
    if len(answer_sequences[0]) >= 2:
        with torch.no_grad():
            changed_inputs = input_vectors.clone()
            changed_inputs[0, 1] += 1.0
            changed_output = block(changed_inputs, token_mask)
            earlier_unchanged = torch.allclose(output[0, 0], changed_output[0, 0])
        print("Position 0 block output unchanged after changing position 1:", earlier_unchanged)
    print("The parameters are still untrained; this lesson assembles one block.")


if __name__ == "__main__":
    main()
