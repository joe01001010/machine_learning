"""Step 12: transform each token independently with an expand/ReLU/project network."""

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


def multi_head_attention(input_vectors, token_mask, num_heads,
                         query_layer, key_layer, value_layer, output_layer):
    """Use the same eight-head causal attention calculation as Step 9."""
    batch_size, sequence_length, embedding_dim = input_vectors.shape
    if num_heads <= 0 or embedding_dim % num_heads != 0:
        raise ValueError("num_heads must be positive and divide embedding_dim evenly.")
    head_width = embedding_dim // num_heads

    queries = query_layer(input_vectors).reshape(
        batch_size, sequence_length, num_heads, head_width
    ).transpose(1, 2)
    keys = key_layer(input_vectors).reshape(
        batch_size, sequence_length, num_heads, head_width
    ).transpose(1, 2)
    values = value_layer(input_vectors).reshape(
        batch_size, sequence_length, num_heads, head_width
    ).transpose(1, 2)

    scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_width)
    causal_allowed = torch.ones(
        sequence_length, sequence_length, dtype=torch.bool, device=input_vectors.device
    ).tril()
    allowed = causal_allowed.unsqueeze(0).unsqueeze(0) & token_mask[:, None, None, :]
    scores = scores.masked_fill(~allowed, float("-inf"))
    # These examples are nonempty and right-padded, with an allowed key per row.
    weights = torch.softmax(scores, dim=-1)
    weights = weights * token_mask[:, None, :, None]
    head_outputs = weights @ values
    concatenated = head_outputs.transpose(1, 2).reshape(
        batch_size, sequence_length, embedding_dim
    )
    output = output_layer(concatenated)
    return output * token_mask.unsqueeze(-1)


def preview(vector, count=4):
    """Display a few entries without printing the entire feature vector."""
    return [round(value, 4) for value in vector[:count].tolist()]


# Prefer the NVIDIA GPU when this PyTorch installation has working CUDA support.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(device))
else:
    print("Running on CPU; CUDA is unavailable in this interpreter.")
print()

# Familiar setup from Step 11: cached data through attention, residual, and LayerNorm.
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
embedding = torch.nn.Embedding(
    len(id_to_token), embedding_dim, padding_idx=pad_id
).to(device)
embedded = embedding(token_ids)
position_codes = make_position_codes(batch_length, embedding_dim, device)
input_vectors = (embedded + position_codes.unsqueeze(0)) * token_mask.unsqueeze(-1)

query_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
key_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
value_layer = torch.nn.Linear(embedding_dim, embedding_dim, bias=False).to(device)
output_layer = torch.nn.Linear(embedding_dim, embedding_dim).to(device)
attention_output = multi_head_attention(
    input_vectors, token_mask, num_heads,
    query_layer, key_layer, value_layer, output_layer,
)
residual_vectors = (input_vectors + attention_output) * token_mask.unsqueeze(-1)
normalization = torch.nn.LayerNorm(embedding_dim).to(device)
normalized_vectors = normalization(residual_vectors) * token_mask.unsqueeze(-1)

# NEW: the same feed-forward network acts on each token's features independently.
# Expand 256 features to 1024, apply ReLU, then project back to 256 features.
hidden_dim = 1024  # Try 512 and compare the intermediate and final shapes.
expand = torch.nn.Linear(embedding_dim, hidden_dim).to(device)
project = torch.nn.Linear(hidden_dim, embedding_dim).to(device)
hidden = expand(normalized_vectors)
activated = torch.relu(hidden)
feed_forward_output = project(activated) * token_mask.unsqueeze(-1)

print("Feed-forward input shape:", tuple(normalized_vectors.shape))
print("Expanded shape:", tuple(hidden.shape))
print("After ReLU shape:", tuple(activated.shape))
print("Projected output shape:", tuple(feed_forward_output.shape))
print()
print(f"FIRST TOKEN: {id_to_token[batch_ids[0][0]]!r}")
print("Input (first four numbers):        ", preview(normalized_vectors[0, 0]))
print("Expanded (first eight numbers):    ", preview(hidden[0, 0], 8))
print("After ReLU (first eight numbers):  ", preview(activated[0, 0], 8))
print("Output (first four numbers):       ", preview(feed_forward_output[0, 0]))
print()
print("ReLU activations all nonnegative:", torch.all(activated >= 0).item())
print("Padded feed-forward outputs all zero:",
      torch.all(feed_forward_output[~token_mask] == 0).item())

# Change a later NORMALIZED vector, then reuse the exact same feed-forward layers.
# This checks the new network's positionwise behavior without rerunning attention.
if len(answer_sequences[0]) >= 2:
    with torch.no_grad():
        changed_normalized = normalized_vectors.clone()
        changed_normalized[0, 1] += 1.0
        changed_hidden = expand(changed_normalized)
        changed_activated = torch.relu(changed_hidden)
        changed_output = project(changed_activated) * token_mask.unsqueeze(-1)
        earlier_unchanged = torch.allclose(feed_forward_output[0, 0], changed_output[0, 0])
    print("Position 0 feed-forward output unchanged after changing position 1:", earlier_unchanged)

print("The same feed-forward layers act separately on every token.")
print("The parameters are still untrained; this step only adds the feed-forward network.")
