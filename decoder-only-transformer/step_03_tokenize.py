"""Step 3: split text into tokens, look up their IDs, and recover the tokens."""

import json
from pathlib import Path
import re
from zipfile import ZipFile


def tokenize(text):
    """Keep words and punctuation as separate tokens, preserving letter case."""
    return re.findall(r"\w+|[^\w\s]", text)


# Reuse the dataset downloaded in Step 2.
archive_path = Path(__file__).resolve().parent / "data" / "SciQ.zip"
if not archive_path.exists():
    raise SystemExit("Run step_02_load_sciq.py first to download the dataset.")

with ZipFile(archive_path) as archive:
    with archive.open("SciQ dataset-2 3/train.json") as training_file:
        train_examples = json.load(training_file)

# The assignment asks us to remove examples without a supporting passage.
print("Training examples before filtering:", len(train_examples))
train_examples = [example for example in train_examples if example["support"].strip()]
print("Training examples with context:", len(train_examples))

# A vocabulary is a collection of distinct tokens. Use training data only.
# Both the input text and the correct answers share the same vocabulary.
vocabulary_tokens = set()
for training_example in train_examples:
    training_prompt = (
        f"question: {training_example['question']} "
        f"context: {training_example['support']}"
    )
    vocabulary_tokens.update(tokenize(training_prompt))
    vocabulary_tokens.update(tokenize(training_example["correct_answer"]))

# Sorting keeps the IDs consistent when we rerun with the same training data.
# ID 0 represents <unk>: a token that was not in the training vocabulary.
id_to_token = ["<unk>"] + sorted(vocabulary_tokens)
token_to_id = {token: token_id for token_id, token in enumerate(id_to_token)}
unknown_id = token_to_id["<unk>"]
print("Vocabulary size (including <unk>):", len(id_to_token))
print()

# Select one example, just as in Step 2. These indices refer to the filtered list.
example_index = 0  # Try 1 or 2 after the first run.
example = train_examples[example_index]
prompt = f"question: {example['question']} context: {example['support']}"
target = example["correct_answer"]

# Tokenization splits the text; encoding looks up an integer ID for each token.
prompt_tokens = tokenize(prompt)
prompt_ids = [token_to_id.get(token, unknown_id) for token in prompt_tokens]
target_tokens = tokenize(target)
target_ids = [token_to_id.get(token, unknown_id) for token in target_tokens]

print("QUESTION:", example["question"])
print("First 12 input tokens:", prompt_tokens[:12])
print("Their IDs:           ", prompt_ids[:12])
print()
print("ANSWER TEXT:  ", target)
print("ANSWER TOKENS:", target_tokens)
print("ANSWER IDs:   ", target_ids)

# Look up the tokens again. This recovers tokens, not original whitespace.
recovered_tokens = [id_to_token[token_id] for token_id in target_ids]
print("RECOVERED ANSWER TOKENS:", recovered_tokens)
