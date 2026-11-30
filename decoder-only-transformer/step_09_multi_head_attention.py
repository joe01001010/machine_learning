"""Step 9: run eight causal attention heads, concatenate them, and project back."""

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
    """Apply the same causal attention calculation independently in each head."""
    batch_size, sequence_length, embedding_dim = input_vectors.shape
    if num_heads <= 0 or embedding_dim % num_heads != 0:
        raise ValueError("num_heads must be positive and divide embedding_dim evenly.")
    head_width = embedding_dim // num_heads

    # NEW: project all 256 features, then divide the projected features into heads.
    # (B, T, 256) -> (B, T, 8, 32) -> (B, 8, T, 32)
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
    # Allowed has shape (B, 1, T, T): the same rules apply to all eight heads.
    allowed = causal_allowed.unsqueeze(0).unsqueeze(0) & token_mask[:, None, None, :]
    scores = scores.masked_fill(~allowed, float("-inf"))
    # Each example is nonempty and right-padded, so every row has an allowed key.
    weights = torch.softmax(scores, dim=-1)
    weights = weights * token_mask[:, None, :, None]
    head_outputs = weights @ values

    # Join all eight 32-number results into one 256-number result per position.
    # reshape handles the noncontiguous layout created by transpose.
    concatenated = head_outputs.transpose(1, 2).reshape(
        batch_size, sequence_length, embedding_dim
    )
    output = output_layer(concatenated)
    # The output projection has a bias, so clear padded positions again afterward.
    output = output * token_mask.unsqueeze(-1)

    shapes = {
        "Q/K/V per head (B, H, T, head width)": tuple(queries.shape),
        "Attention weights (B, H, T, T)": tuple(weights.shape),
        "Per-head outputs (B, H, T, head width)": tuple(head_outputs.shape),
        "Concatenated heads (B, T, 256)": tuple(concatenated.shape),
        "Projected output (B, T, 256)": tuple(output.shape),
    }
    return output, weights, shapes


def print_attention(title, weights, example_index, batch_ids, id_to_token):
    """Display one selected head; rows receive and columns supply information."""
    labels = [f"{position}:{id_to_token[token_id]}"
              for position, token_id in enumerate(batch_ids[example_index])]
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

# Familiar setup from Step 8: cached data, training vocabulary, and padded inputs.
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
output, attention_weights, shapes = multi_head_attention(
    input_vectors, token_mask, num_heads,
    query_layer, key_layer, value_layer, output_layer,
)

print(f"{num_heads} heads x {embedding_dim // num_heads} numbers per head = {embedding_dim}")
print("Input vectors (B, T, 256):", tuple(input_vectors.shape))
for label, shape in shapes.items():
    print(f"{label}: {shape}")
print()

head_to_inspect = 0  # Try 1 to inspect the second head; valid indices are 0 through 7.
if not 0 <= head_to_inspect < num_heads:
    raise ValueError("head_to_inspect must be an index from 0 through num_heads - 1.")
selected_weights = attention_weights[:, head_to_inspect]
print(f"HEAD {head_to_inspect} (zero-based): rows receive; columns supply value vectors.")
print_attention("Example 1:", selected_weights, 0, batch_ids, id_to_token)
print_attention("Example 2 (padding remains zero):", selected_weights, 1, batch_ids, id_to_token)

# Verify the same causal behavior after combining heads and projecting their output.
if len(answer_sequences[0]) >= 2:
    with torch.no_grad():
        changed_inputs = input_vectors.clone()
        changed_inputs[0, 1] += 1.0
        changed_output, _, _ = multi_head_attention(
            changed_inputs, token_mask, num_heads,
            query_layer, key_layer, value_layer, output_layer,
        )
        earlier_unchanged = torch.allclose(output[0, 0], changed_output[0, 0])
    print("Earlier output unchanged after changing a later input vector:", earlier_unchanged)
padding_zero = torch.all(output[~token_mask] == 0).item()
print("Padded output vectors all zero:", padding_zero)
print("Compare the second row across heads; position 0 can only read itself.")
print("All weights are still untrained. This step only combines eight attention heads.")
