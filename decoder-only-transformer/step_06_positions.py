"""Step 6: add a position vector to each token embedding."""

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
    """Make fixed sinusoidal vectors for positions 0, 1, ...; width is even."""
    positions = torch.arange(sequence_length, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, embedding_dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / embedding_dim)
    )
    codes = torch.zeros(sequence_length, embedding_dim)
    codes[:, 0::2] = torch.sin(positions * frequencies)
    codes[:, 1::2] = torch.cos(positions * frequencies)
    return codes


def preview(vector):
    """Display only four numbers from a 256-number vector."""
    return [round(value, 4) for value in vector[:4].tolist()]


# Familiar setup from Step 5: data, vocabulary, padding, and embeddings.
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

token_ids = torch.tensor(batch_ids, dtype=torch.long)
token_mask = torch.tensor(batch_masks, dtype=torch.bool)
torch.manual_seed(42)
embedding_dim = 256
embedding = torch.nn.Embedding(len(id_to_token), embedding_dim, padding_idx=pad_id)
embedded = embedding(token_ids)

# NEW: add the same position codes to each example in the batch.
# unsqueeze(0) gives the codes shape (1, positions, 256) for batch sharing.
position_codes = make_position_codes(batch_length, embedding_dim)
positioned = embedded + position_codes.unsqueeze(0)

# Adding a position code makes a padding vector nonzero too. Clear it again.
# unsqueeze(-1) lets each mask value multiply all 256 values at its position.
masked_vectors = positioned * token_mask.unsqueeze(-1)

print("POSITION CODES (first four numbers):")
for position in range(batch_length):
    print(f"Position {position}: {preview(position_codes[position])}")
print()
print("Embedding batch shape:", tuple(embedded.shape))
print("Shape after adding position:", tuple(masked_vectors.shape))
print("TOKEN MASKS (1 = real token, 0 = padding):", batch_masks)
for example_index, row in enumerate(batch_ids):
    for position, token_id in enumerate(row):
        if token_id == pad_id:
            print("<pad> after clearing padding:", preview(masked_vectors[example_index, position]))
print()

# A separate teaching example repeats one token inside one sequence.
# This does not change any SciQ answer or the vocabulary.
probe_token = "gravity"
probe_count = 2  # Try 3 to see this token at a third position.
probe_ids = torch.tensor([[token_to_id[probe_token]] * probe_count], dtype=torch.long)
probe_embeddings = embedding(probe_ids)
probe_codes = make_position_codes(probe_count, embedding_dim)
probe_positioned = probe_embeddings + probe_codes.unsqueeze(0)

print(f"SAME TOKEN IN DIFFERENT POSITIONS: {[probe_token] * probe_count}")
for position in range(probe_count):
    print(f"Position {position} (first four numbers):")
    print("  Token embedding:", preview(probe_embeddings[0, position]))
    print("  Position code:  ", preview(probe_codes[position]))
    print("  Sum:            ", preview(probe_positioned[0, position]))

print()
print("Same base embeddings at positions 0 and 1:",
      torch.equal(probe_embeddings[0, 0], probe_embeddings[0, 1]))
print("Same vectors after adding position:",
      torch.equal(probe_positioned[0, 0], probe_positioned[0, 1]))
