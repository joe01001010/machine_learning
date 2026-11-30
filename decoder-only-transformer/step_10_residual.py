"""Step 10: add the attention output back to its input with a residual connection."""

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


def preview(vector):
    """Display only four numbers from a 256-number vector."""
    return [round(value, 4) for value in vector[:4].tolist()]


# Prefer the NVIDIA GPU when this PyTorch installation has working CUDA support.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(device))
else:
    print("Running on CPU; CUDA is unavailable in this interpreter.")
print()

# Familiar setup from Step 9: cached data, training vocabulary, and padded inputs.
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

# NEW: a residual connection adds the attention update to its input.
# Scale 1.0 is ordinary residual addition. Try 0.0 to disable the update.
attention_scale = 1.0
residual_vectors = (
    input_vectors + attention_scale * attention_output
) * token_mask.unsqueeze(-1)

print("Input shape:", tuple(input_vectors.shape))
print("Attention update shape:", tuple(attention_output.shape))
print("Residual shape:", tuple(residual_vectors.shape))
print("Attention scale:", attention_scale)
print()
print(f"FIRST TOKEN: {id_to_token[batch_ids[0][0]]!r} (first four numbers)")
print("Input:                  ", preview(input_vectors[0, 0]))
print("Scaled attention update:", preview(attention_scale * attention_output[0, 0]))
print("Residual sum:           ", preview(residual_vectors[0, 0]))
print()
print("Residual equals input:", torch.allclose(residual_vectors, input_vectors))
print("Padded residual vectors all zero:", torch.all(residual_vectors[~token_mask] == 0).item())

# Reuse the exact attention layers to check that the residual preserves causality.
if len(answer_sequences[0]) >= 2:
    with torch.no_grad():
        changed_inputs = input_vectors.clone()
        changed_inputs[0, 1] += 1.0
        changed_attention = multi_head_attention(
            changed_inputs, token_mask, num_heads,
            query_layer, key_layer, value_layer, output_layer,
        )
        changed_residual = (
            changed_inputs + attention_scale * changed_attention
        ) * token_mask.unsqueeze(-1)
        earlier_unchanged = torch.allclose(residual_vectors[0, 0], changed_residual[0, 0])
    print("Earlier residual unchanged after changing a later input vector:", earlier_unchanged)

print("Try attention_scale = 0.0: the residual should equal the original input.")
print("The parameters are still untrained; this step only adds the residual connection.")
