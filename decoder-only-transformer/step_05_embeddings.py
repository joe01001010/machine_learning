"""Step 5: look up a 256-number embedding vector for each token in a batch."""

import json
import re
from pathlib import Path
from zipfile import ZipFile

import torch


def tokenize(text):
    """Use the same word/punctuation tokenizer as Step 3."""
    return re.findall(r"\w+|[^\w\s]", text)


# Familiar setup from Steps 3 and 4: load data and build the same vocabulary.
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

example_indices = [0, 2]  # Later, try [0, 0] to repeat the same answer.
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

# NEW: a tensor is PyTorch's array of numbers. Token IDs use integer values.
token_ids = torch.tensor(batch_ids, dtype=torch.long)

# An embedding table has one row per vocabulary entry, with 256 numbers per row.
# A fixed seed makes this example's random initialization repeatable.
torch.manual_seed(42)
embedding_dim = 256
embedding = torch.nn.Embedding(
    num_embeddings=len(id_to_token),
    embedding_dim=embedding_dim,
    padding_idx=pad_id,
)

# Each token ID selects its row from the embedding table.
embedded = embedding(token_ids)

print("TOKEN IDs:")
print(token_ids)
print("Token ID shape (examples, positions):", tuple(token_ids.shape))
print("Embedding table shape (vocabulary, numbers per token):", tuple(embedding.weight.shape))
print("Embedded batch shape (examples, positions, numbers per token):", tuple(embedded.shape))
print()

# Show only four numbers from each 256-number vector.
preview_size = 4
print(f"FIRST {preview_size} NUMBERS OF EACH TOKEN VECTOR:")
for example_index, row in enumerate(batch_ids):
    print(f"Example {example_index + 1}:")
    for position, token_id in enumerate(row):
        preview = embedded[example_index, position, :preview_size].tolist()
        rounded_preview = [round(value, 4) for value in preview]
        print(f"  {id_to_token[token_id]!r} (ID {token_id}): {rounded_preview}")

print()
print("TOKEN MASKS (1 = real token, 0 = padding):", batch_masks)
print("These vectors start randomly; training will adjust the non-padding rows.")
