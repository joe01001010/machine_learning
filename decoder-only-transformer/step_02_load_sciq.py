"""Step 2: load real SciQ examples and inspect one input/answer pair."""

import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


# Download the original SciQ dataset once and keep it beside this script.
SCIQ_URL = "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip"
data_dir = Path(__file__).resolve().parent / "data"
data_dir.mkdir(exist_ok=True)
archive_path = data_dir / "SciQ.zip"

if not archive_path.exists():
    print("Downloading SciQ (about 3 MB)...", flush=True)
    with urlopen(SCIQ_URL, timeout=60) as response:
        archive_path.write_bytes(response.read())

# JSON stores the training examples as a list of dictionaries.
with ZipFile(archive_path) as archive:
    with archive.open("SciQ dataset-2 3/train.json") as training_file:
        train_examples = json.load(training_file)

print("Training examples:", len(train_examples))

# Python counts from zero: index 0 means the first example.
example_index = 0  # Try changing this to 1 or 2, then run again.
example = train_examples[example_index]
print("Fields in one example:", list(example))
print()

# These are the same input and target formatting rules from Step 1.
prompt = f"question: {example['question']} context: {example['support']}"
target = example["correct_answer"]

print("INPUT (what the model receives):")
print(prompt)
print()
print("TARGET (what the model should learn to generate):")
print(target)
