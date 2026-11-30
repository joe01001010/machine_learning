"""Step 14: project each block output into scores for every vocabulary token."""

import json
from pathlib import Path
from zipfile import ZipFile

import torch

from step_13_transformer_block import CausalTransformerBlock, make_position_codes, tokenize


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
    embedding = torch.nn.Embedding(
        len(id_to_token), embedding_dim, padding_idx=pad_id
    ).to(device)
    block = CausalTransformerBlock(
        embedding_dim=embedding_dim, num_heads=8, hidden_dim=1024
    ).to(device)

    # NEW: one output score (a logit) for EVERY vocabulary entry at each position.
    prediction_head = torch.nn.Linear(embedding_dim, len(id_to_token)).to(device)

    with torch.no_grad():
        embedded = embedding(token_ids)
        position_codes = make_position_codes(batch_length, embedding_dim, device)
        input_vectors = (embedded + position_codes.unsqueeze(0)) * token_mask.unsqueeze(-1)
        block_output = block(input_vectors, token_mask)
        logits = prediction_head(block_output)

    example_to_inspect = 0
    position_to_inspect = 0  # Try 1 to inspect predictions after the second real token.
    if not 0 <= example_to_inspect < len(answer_sequences):
        raise ValueError("example_to_inspect must select an example in this batch.")
    if not 0 <= position_to_inspect < len(answer_sequences[example_to_inspect]):
        raise ValueError("position_to_inspect must select a real token, not padding.")

    selected_logits = logits[example_to_inspect, position_to_inspect]
    probabilities = torch.softmax(selected_logits, dim=-1)
    visible_prefix = [
        id_to_token[token_id]
        for token_id in batch_ids[example_to_inspect][:position_to_inspect + 1]
    ]

    print("Block output shape (examples, positions, features):", tuple(block_output.shape))
    print("Logit shape (examples, positions, vocabulary):", tuple(logits.shape))
    print("Selected probability vector shape:", tuple(probabilities.shape))
    print()
    print("Visible prefix through the selected position:", visible_prefix)
    print(f"These scores describe candidates for the NEXT token, after position {position_to_inspect}.")
    probability_sum = probabilities.sum()
    print("Probabilities finite:", torch.isfinite(probabilities).all().item())
    print(f"Sum over the WHOLE vocabulary: {probability_sum.item():.6f}")
    print("Probability sum close to 1:",
          torch.allclose(probability_sum, torch.ones_like(probability_sum)))
    print()

    top_k = 5
    top_probabilities, top_ids = torch.topk(probabilities, k=min(top_k, len(id_to_token)))
    print(f"TOP {top_k} NEXT-TOKEN CANDIDATES (random, untrained parameters):")
    print(f"{'ID':>7} {'Token':<26}{'Logit':>12}{'Probability':>16}")
    for token_id, probability in zip(top_ids.tolist(), top_probabilities.tolist()):
        token_name = repr(id_to_token[token_id])
        logit = selected_logits[token_id].item()
        print(f"{token_id:>7} {token_name:<26}{logit:>12.4f}{probability:>16.8f}")
    print()

    # Reuse the same block and prediction head to check that future inputs remain hidden.
    if len(answer_sequences[0]) >= 2:
        with torch.no_grad():
            changed_inputs = input_vectors.clone()
            changed_inputs[0, 1] += 1.0
            changed_logits = prediction_head(block(changed_inputs, token_mask))
            earlier_unchanged = torch.allclose(logits[0, 0], changed_logits[0, 0])
        print("Position 0 logits unchanged after changing position 1:", earlier_unchanged)
    print("The model is untrained; training will adjust these next-token scores.")


if __name__ == "__main__":
    main()
