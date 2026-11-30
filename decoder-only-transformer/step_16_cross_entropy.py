"""Step 16: measure next-token prediction error with cross-entropy loss."""

import json
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn.functional as F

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

    # Familiar setup from Step 15: cached data and the same training-only vocabulary.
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

    id_to_token = ["<unk>"] + sorted(vocabulary_tokens) + ["<pad>", "<bos>", "<eos>"]
    token_to_id = {token: token_id for token_id, token in enumerate(id_to_token)}
    unknown_id = token_to_id["<unk>"]
    pad_id = token_to_id["<pad>"]
    bos_id = token_to_id["<bos>"]
    eos_id = token_to_id["<eos>"]

    example_indices = [0, 2]
    input_sequences = []
    target_sequences = []
    for example_index in example_indices:
        answer = train_examples[example_index]["correct_answer"]
        answer_ids = [token_to_id.get(token, unknown_id) for token in tokenize(answer)]
        full_sequence = [bos_id] + answer_ids + [eos_id]
        input_sequences.append(full_sequence[:-1])
        target_sequences.append(full_sequence[1:])

    batch_length = max(len(sequence) for sequence in input_sequences)
    batch_inputs = [
        sequence + [pad_id] * (batch_length - len(sequence))
        for sequence in input_sequences
    ]
    batch_targets = [
        sequence + [pad_id] * (batch_length - len(sequence))
        for sequence in target_sequences
    ]
    input_ids = torch.tensor(batch_inputs, dtype=torch.long, device=device)
    target_ids = torch.tensor(batch_targets, dtype=torch.long, device=device)
    input_mask = input_ids != pad_id
    valid_mask = target_ids != pad_id

    torch.manual_seed(42)
    embedding_dim = 256
    embedding = torch.nn.Embedding(
        len(id_to_token), embedding_dim, padding_idx=pad_id
    ).to(device)
    block = CausalTransformerBlock(
        embedding_dim=embedding_dim, num_heads=8, hidden_dim=1024
    ).to(device)
    prediction_head = torch.nn.Linear(embedding_dim, len(id_to_token)).to(device)

    with torch.no_grad():
        embedded = embedding(input_ids)
        position_codes = make_position_codes(batch_length, embedding_dim, device)
        input_vectors = (embedded + position_codes.unsqueeze(0)) * input_mask.unsqueeze(-1)
        logits = prediction_head(block(input_vectors, input_mask))

        # NEW: cross-entropy receives RAW logits, with one correct class ID per row.
        # Flatten the example/position axes, then restore the per-position layout.
        # Only PAD targets are ignored; EOS and <unk> (ID 0) are real targets.
        per_token_losses = F.cross_entropy(
            logits.reshape(-1, len(id_to_token)),
            target_ids.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).reshape_as(target_ids)

        # Ignored PAD positions have zero loss. Divide by REAL targets, not padded size.
        batch_loss = per_token_losses.sum() / valid_mask.sum()

    print("Logit shape:", tuple(logits.shape), "| Target shape:", tuple(target_ids.shape))
    print()
    print("PER-TOKEN LOSS (Use? 1 = included in the mean, 0 = padding ignored):")
    print(f"{'Example':>7} {'Position':>8} {'Next-token target':<24} {'Loss':>12} {'Use?':>6}")
    loss_rows = per_token_losses.tolist()
    valid_rows = valid_mask.int().tolist()
    for example_index, target_row in enumerate(batch_targets):
        for position, target_id in enumerate(target_row):
            target_name = id_to_token[target_id]
            print(f"{example_index + 1:>7} {position:>8} {target_name!r:<24} "
                  f"{loss_rows[example_index][position]:>12.6f} {valid_rows[example_index][position]:>6}")
    print()
    used_count = valid_mask.sum().item()
    ignored_count = target_ids.numel() - used_count
    print("Targets used:", used_count)
    print("Padding targets ignored:", ignored_count)
    print(f"Mean loss over the {used_count} real targets: {batch_loss.item():.6f}")
    print()

    example_to_inspect = 0
    position_to_inspect = 0  # Try 1; only the inspected position changes, not the batch mean.
    if not 0 <= example_to_inspect < len(input_sequences):
        raise ValueError("example_to_inspect must select an example in this batch.")
    if not 0 <= position_to_inspect < len(input_sequences[example_to_inspect]):
        raise ValueError("position_to_inspect must select a real prediction position.")

    selected_logits = logits[example_to_inspect, position_to_inspect]
    target_id = target_ids[example_to_inspect, position_to_inspect].item()
    selected_log_probs = F.log_softmax(selected_logits, dim=-1)
    target_log_probability = selected_log_probs[target_id]
    p_correct = target_log_probability.exp()
    manual_loss = -target_log_probability
    selected_cross_entropy = per_token_losses[example_to_inspect, position_to_inspect]

    print(f"INSPECT EXAMPLE {example_to_inspect + 1}, POSITION {position_to_inspect}:")
    print("Correct next-token target:", repr(id_to_token[target_id]))
    print(f"Probability assigned to that target: {p_correct.item():.8f}")
    print(f"Negative log probability: {manual_loss.item():.6f}")
    print(f"Cross-entropy at this position: {selected_cross_entropy.item():.6f}")
    print("Manual loss matches cross-entropy:", torch.allclose(manual_loss, selected_cross_entropy))
    print("Batch loss is finite:", torch.isfinite(batch_loss).item())
    print()
    print("Answer-only loss demo: question/context conditioning comes before QA training.")
    print("The model is untrained; this step measures its prediction error.")


if __name__ == "__main__":
    main()
