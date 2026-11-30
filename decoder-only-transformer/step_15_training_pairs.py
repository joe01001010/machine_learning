"""Step 15: align each input token with the next token it should predict."""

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

    # Familiar setup: the cached data and training-only word/punctuation vocabulary.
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

    # Append both new markers AFTER the old vocabulary, preserving all previous IDs.
    id_to_token = ["<unk>"] + sorted(vocabulary_tokens) + ["<pad>", "<bos>", "<eos>"]
    token_to_id = {token: token_id for token_id, token in enumerate(id_to_token)}
    unknown_id = token_to_id["<unk>"]
    pad_id = token_to_id["<pad>"]
    bos_id = token_to_id["<bos>"]
    eos_id = token_to_id["<eos>"]

    example_indices = [0, 2]  # Try [0, 1] so both answers have equal lengths.
    full_sequences = []
    input_sequences = []
    target_sequences = []
    for example_index in example_indices:
        answer = train_examples[example_index]["correct_answer"]
        answer_ids = [token_to_id.get(token, unknown_id) for token in tokenize(answer)]

        # NEW: each position's target is one token AHEAD of its input.
        # Shift BEFORE padding, so a short answer still predicts <eos> correctly.
        full_sequence = [bos_id] + answer_ids + [eos_id]
        full_sequences.append(full_sequence)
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
    # This mask identifies target positions to learn from in a later step.
    learning_mask = target_ids != pad_id

    # Familiar embedding -> positions -> one causal block -> vocabulary scores.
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
        block_output = block(input_vectors, input_mask)
        logits = prediction_head(block_output)

    print("Input ID shape:", tuple(input_ids.shape))
    print("Target ID shape:", tuple(target_ids.shape))
    print("Logit shape (examples, positions, vocabulary):", tuple(logits.shape))
    print()
    print("FULL SEQUENCES BEFORE SHIFTING:")
    for example_index, sequence in enumerate(full_sequences):
        print(f"Example {example_index + 1}:", [id_to_token[token_id] for token_id in sequence])
    print()

    learning_rows = learning_mask.int().tolist()
    print("ALIGNED NEXT-TOKEN PAIRS (Learn? 1 = real target, 0 = padding to ignore):")
    for example_index, (input_row, target_row) in enumerate(zip(batch_inputs, batch_targets)):
        print(f"Example {example_index + 1}:")
        print(f"{'Position':>8} {'Input token':<24} {'Next-token target':<24} {'Learn?':>8}")
        for position, (input_id, target_id) in enumerate(zip(input_row, target_row)):
            input_token = id_to_token[input_id]
            target_token = id_to_token[target_id]
            print(f"{position:>8} {input_token!r:<24} {target_token!r:<24} "
                  f"{learning_rows[example_index][position]:>8}")
        print()

    # Check the actual padded tensors still preserve the next-token shift.
    overlap_mask = input_mask[:, 1:]
    overlap_matches = torch.equal(
        target_ids[:, :-1][overlap_mask], input_ids[:, 1:][overlap_mask]
    )
    last_target_positions = learning_mask.sum(dim=-1) - 1
    final_targets = target_ids.gather(1, last_target_positions.unsqueeze(1)).squeeze(1)
    print("Shifted token overlap matches:", overlap_matches)
    print("Every final real target is <eos>:", torch.all(final_targets == eos_id).item())
    print("All padding targets are marked to ignore:",
          torch.all(~learning_mask[target_ids == pad_id]).item())
    print("Logit rows align with target positions:", logits.shape[:2] == target_ids.shape)
    print("Answer-only mechanics: question/context conditioning comes before actual QA training.")
    print("This step prepares aligned pairs; it does not calculate a loss or train the model.")


if __name__ == "__main__":
    main()
