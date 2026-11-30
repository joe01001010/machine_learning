"""Step 4: pad two answer sequences and mark which positions are real tokens."""

import json
import re
from pathlib import Path
from zipfile import ZipFile


def tokenize(text):
    """Use the same word/punctuation tokenizer as Step 3."""
    return re.findall(r"\w+|[^\w\s]", text)


# Repeat Step 3's data loading and training-only vocabulary setup.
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

# Append <pad> so all token IDs from Step 3 stay the same. <unk> remains ID 0.
id_to_token = ["<unk>"] + sorted(vocabulary_tokens) + ["<pad>"]
token_to_id = {token: token_id for token_id, token in enumerate(id_to_token)}
unknown_id = token_to_id["<unk>"]
pad_id = token_to_id["<pad>"]

# Use two real answers with different token counts. Indices use the filtered list.
example_indices = [0, 2]  # Later, try [0, 1], whose answers have equal lengths.
answers = []
answer_sequences = []
for example_index in example_indices:
    answer = train_examples[example_index]["correct_answer"]
    answers.append(answer)
    tokens = tokenize(answer)
    answer_sequences.append([token_to_id.get(token, unknown_id) for token in tokens])

# NEW: every row in this batch will have the longest answer's token count.
batch_length = max(len(sequence) for sequence in answer_sequences)
batch_ids = []
batch_masks = []
for sequence in answer_sequences:
    padding_count = batch_length - len(sequence)
    padded_sequence = sequence + [pad_id] * padding_count
    token_mask = [1] * len(sequence) + [0] * padding_count
    batch_ids.append(padded_sequence)
    batch_masks.append(token_mask)

print("ANSWERS:", answers)
print("BEFORE PADDING:", answer_sequences)
print("<pad> token ID:", pad_id)
print()
print("PADDED TOKEN IDs:")
for row in batch_ids:
    print(row)
print()
print("PADDED TOKENS (the same rows shown as text):")
for row in batch_ids:
    print([id_to_token[token_id] for token_id in row])
print()
print("TOKEN MASKS (1 = real token, 0 = padding):")
for row in batch_masks:
    print(row)
print()
print("Batch shape (examples, tokens per example):", (len(batch_ids), batch_length))
