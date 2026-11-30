"""Step 8: block attention to future positions, keeping the padding mask too."""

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


def make_attention_weights(scores, allowed, token_mask):
    """Mask keys before softmax, then clear padded query rows."""
    # Each example here is nonempty and right-padded, so every row has an
    # allowed real key. No row passed to softmax contains only -infinity.
    masked_scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(masked_scores, dim=-1)
    return weights * token_mask.unsqueeze(-1)


def print_attention(title, weights, example_index, batch_ids, id_to_token):
    """Label rows as receiving positions and columns as supplying positions."""
    row = batch_ids[example_index]
    labels = [f"{position}:{id_to_token[token_id]}" for position, token_id in enumerate(row)]
    width = max(16, max(len(label) for label in labels) + 2)
    print(title)
    print(" " * width + "".join(f"{label:>{width}}" for label in labels))
    for position, label in enumerate(labels):
        row_weights = weights[example_index, position].detach().tolist()
        print(f"{label:>{width}}" + "".join(f"{weight:>{width}.4f}" for weight in row_weights))
    row_sums = weights[example_index].sum(dim=-1).detach().tolist()
    print("Row sums (1 for real queries, 0 for padding):", [round(value, 4) for value in row_sums])
    print()


# Prefer the NVIDIA GPU when this PyTorch installation has working CUDA support.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(device))
else:
    print("Running on CPU; CUDA is unavailable in this interpreter.")
print()

# Familiar setup from Step 7: data, vocabulary, padded inputs, and Q/K/V vectors.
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

example_indices = [0, 2]  # Try [0, 1] to remove padding while keeping the causal mask.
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
embedding = torch.nn.Embedding(
    len(id_to_token), embedding_dim, padding_idx=pad_id
).to(device)
embedded = embedding(token_ids)
position_codes = make_position_codes(batch_length, embedding_dim, device)
input_vectors = (embedded + position_codes.unsqueeze(0)) * token_mask.unsqueeze(-1)

query_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
key_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
value_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
queries = query_layer(input_vectors)
keys = key_layer(input_vectors)
values = value_layer(input_vectors)
scores = queries @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])

# BEFORE: Step 7's padding-only mask. Real queries can read all real keys.
padding_allowed = token_mask.unsqueeze(1)
before_weights = make_attention_weights(scores, padding_allowed, token_mask)

# NEW: a lower triangle allows the current position and earlier positions.
# True means allowed in our manual attention calculation; False means blocked.
causal_allowed = torch.ones(
    batch_length, batch_length, dtype=torch.bool, device=device
).tril()
combined_allowed = causal_allowed.unsqueeze(0) & padding_allowed

# AFTER: use the SAME scores, blocking both future keys and padding keys.
causal_weights = make_attention_weights(scores, combined_allowed, token_mask)
attended = causal_weights @ values

print("CAUSAL ALLOW MASK (1 = current/earlier position, 0 = future position):")
for row in causal_allowed.int().tolist():
    print(row)
print()
print("ATTENTION TABLES: rows receive information; columns supply value vectors.")
print_attention("Example 1 BEFORE causal masking:", before_weights, 0, batch_ids, id_to_token)
print_attention("Example 1 AFTER causal masking:", causal_weights, 0, batch_ids, id_to_token)
print_attention("Example 2 AFTER causal masking (padding still blocked):",
                causal_weights, 1, batch_ids, id_to_token)
print("Output shape (examples, positions, numbers):", tuple(attended.shape))
print()

# A small behavior check: change only a LATER input vector, keeping the same
# layers and mask. The earlier causal output must remain unchanged.
if len(answer_sequences[0]) >= 2:
    with torch.no_grad():
        changed_inputs = input_vectors.clone()
        changed_inputs[0, 1] += 1.0
        changed_queries = query_layer(changed_inputs)
        changed_keys = key_layer(changed_inputs)
        changed_values = value_layer(changed_inputs)
        changed_scores = (
            changed_queries @ changed_keys.transpose(-2, -1)
            / math.sqrt(changed_keys.shape[-1])
        )
        changed_weights = make_attention_weights(changed_scores, combined_allowed, token_mask)
        changed_attended = changed_weights @ changed_values
        earlier_unchanged = torch.allclose(attended[0, 0], changed_attended[0, 0])
    print("Earlier output unchanged after changing a later input vector:", earlier_unchanged)

print("Position 0 can read itself; position 1 can read positions 0 and 1.")
print("The same rule continues for longer sequences. Training comes later.")
