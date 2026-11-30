"""Step 7: inspect one head of self-attention and its weighted output vectors."""

import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

import torch


def tokenize(text):
    """Use the same word/punctuation tokenizer as Step 3."""
    return re.findall(r"\w+|[^\w\s]", text)


def make_position_codes(sequence_length, embedding_dim):
    """Use the same fixed sinusoidal position vectors as Step 6."""
    positions = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, embedding_dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / embedding_dim)
    )
    codes = torch.zeros(sequence_length, embedding_dim)
    codes[:, 0::2] = torch.sin(positions * frequencies)
    codes[:, 1::2] = torch.cos(positions * frequencies)
    return codes


# Familiar setup from Step 6: data, vocabulary, padding, embeddings, and positions.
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

example_indices = [0, 2]  # Try [0, 1] to inspect two answers without padding.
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

token_ids = torch.tensor(batch_ids, dtype=torch.long)
token_mask = torch.tensor(batch_masks, dtype=torch.bool)
torch.manual_seed(42)
embedding_dim = 256
embedding = torch.nn.Embedding(len(id_to_token), embedding_dim, padding_idx=pad_id)
embedded = embedding(token_ids)
position_codes = make_position_codes(batch_length, embedding_dim)
input_vectors = (embedded + position_codes.unsqueeze(0)) * token_mask.unsqueeze(-1)

# NEW: learnable transformations make queries, keys, and values from the SAME input.
# This lesson uses one head so we can inspect its complete attention table.
query_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
key_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
value_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
queries = query_layer(input_vectors)
keys = key_layer(input_vectors)
values = value_layer(input_vectors)

# Compare every query with every key within its own example.
# Divide by sqrt(key width) to scale the scores before softmax.
scores = queries @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])

# Padding MASK: block padded key columns BEFORE converting scores into weights.
# A masked score of -infinity becomes a weight of zero under softmax.
scores = scores.masked_fill(~token_mask.unsqueeze(1), float("-inf"))
attention_weights = torch.softmax(scores, dim=-1)

# Clear padded query rows too: their outputs are unused filler positions.
attention_weights = attention_weights * token_mask.unsqueeze(-1)

# Each output is a weighted combination of the VALUE vectors in its example.
attended = attention_weights @ values

print("Input vector shape (examples, positions, numbers):", tuple(input_vectors.shape))
print("Attention weight shape (examples, query positions, key positions):",
      tuple(attention_weights.shape))
print("Output vector shape:", tuple(attended.shape))
print()
print("ATTENTION WEIGHTS: rows receive information; columns supply value vectors.")
for example_index, row in enumerate(batch_ids):
    labels = [f"{position}:{id_to_token[token_id]}" for position, token_id in enumerate(row)]
    width = max(16, max(len(label) for label in labels) + 2)
    print(f"Example {example_index + 1} (positions start at 0):")
    print(" " * width + "".join(f"{label:>{width}}" for label in labels))
    for position, label in enumerate(labels):
        weights = attention_weights[example_index, position].detach().tolist()
        print(f"{label:>{width}}" + "".join(f"{weight:>{width}.4f}" for weight in weights))
    row_sums = attention_weights[example_index].sum(dim=-1).detach().tolist()
    print("Row sums (1 for real queries, 0 for padding):", [round(value, 4) for value in row_sums])
    print()

weights = attention_weights[0, 0].detach().tolist()
print("READ THE FIRST ROW:")
print(f"To make the output for {id_to_token[batch_ids[0][0]]!r}, mix:")
for position, token_id in enumerate(batch_ids[0]):
    print(f"  {weights[position]:.4f} x the value vector for {id_to_token[token_id]!r}")
output_preview = [round(value, 4) for value in attended[0, 0, :4].tolist()]
print("First four numbers of that output vector:", output_preview)
print()
print("The embedding and Q/K/V weights start randomly; training will adjust them.")
print("Real tokens can read all real positions here. Causal masking comes next.")
