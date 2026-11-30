"""Official SciQ splits, training-only vocabulary, and answer-only supervision."""

import hashlib
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen
from zipfile import ZipFile

import torch

SCIQ_URL = "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip"
IGNORE_INDEX = -100


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)


def format_prompt(record):
    return f"question: {record['question']} context: {record['support']}"


def records_fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_sciq(data_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "SciQ.zip"
    if not archive_path.exists():
        print("Downloading the official SciQ archive...", flush=True)
        with urlopen(SCIQ_URL, timeout=120) as response:
            archive_path.write_bytes(response.read())
    splits, counts = {}, {}
    with ZipFile(archive_path) as archive:
        for split, filename in (("train", "train.json"), ("validation", "valid.json"), ("test", "test.json")):
            with archive.open(f"SciQ dataset-2 3/{filename}") as source:
                raw = json.load(source)
            records = [dict(row, id=f"{split}:{i}") for i, row in enumerate(raw) if row["support"].strip()]
            splits[split] = records
            counts[split] = {"original": len(raw), "filtered": len(records)}
    return splits, {"counts": counts, "dataset_fingerprint": records_fingerprint(splits)}


class Vocabulary:
    def __init__(self, tokens):
        self.itos = list(tokens)
        self.stoi = {word: i for i, word in enumerate(self.itos)}
        for name, token in (("unk_id", "<unk>"), ("pad_id", "<pad>"), ("bos_id", "<bos>"),
                            ("eos_id", "<eos>"), ("answer_id", "<answer>")):
            setattr(self, name, self.stoi[token])

    @classmethod
    def from_records(cls, records):
        words = set()
        for row in records:
            words.update(tokenize(format_prompt(row)))
            words.update(tokenize(row["correct_answer"]))
        return cls(["<unk>"] + sorted(words) + ["<pad>", "<bos>", "<eos>", "<answer>"])

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(word, self.unk_id) for word in tokenize(text)]

    def decode(self, ids):
        special = {self.pad_id, self.bos_id, self.eos_id, self.answer_id}
        tokens = []
        for item in ids:
            item = int(item)
            if item == self.eos_id:
                break
            if item not in special:
                tokens.append(self.itos[item])
        text = " ".join(tokens)
        text = re.sub(r"\s+([.,;:!?%])", r"\1", text)
        text = re.sub(r"\s*([\-/’'])\s*", r"\1", text)
        text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)
        text = re.sub(r"([\(\[])\s+", r"\1", text)
        return re.sub(r"\s+([\)\]])", r"\1", text).strip()

    def to_dict(self):
        return {"tokens": self.itos, "tokenizer": "case-sensitive word/punctuation regex"}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["tokens"])


def encode_prompt(record, vocab, cfg, architecture):
    prompt = vocab.encode(format_prompt(record))[:cfg.max_source_tokens - 2]
    last = vocab.answer_id if architecture == "decoder_only" else vocab.eos_id
    return [vocab.bos_id] + prompt + [last]


def encode_record(record, vocab, cfg, architecture):
    source = encode_prompt(record, vocab, cfg, architecture)
    answer = vocab.encode(record["correct_answer"])[:cfg.max_answer_tokens - 1] + [vocab.eos_id]
    if architecture == "encoder_decoder":
        return {"input_ids": source, "decoder_input_ids": [vocab.bos_id] + answer[:-1], "labels": answer}
    if architecture != "decoder_only":
        raise ValueError(f"Unknown architecture: {architecture}")
    full = source + answer
    # The <answer> position predicts the FIRST answer token. Prompt targets do not count.
    labels = [IGNORE_INDEX] * (len(source) - 1) + answer
    return {"input_ids": full[:-1], "labels": labels}


def collate_examples(examples, pad_id):
    result = {}
    for key in examples[0]:
        length = max(len(example[key]) for example in examples)
        fill = IGNORE_INDEX if key == "labels" else pad_id
        result[key] = torch.tensor([example[key] + [fill] * (length - len(example[key])) for example in examples], dtype=torch.long)
    result["attention_mask"] = result["input_ids"] != pad_id
    if "decoder_input_ids" in result:
        result["decoder_attention_mask"] = result["decoder_input_ids"] != pad_id
    return result


def freeze_test_subset(test_records, data_dir, size=100, seed=42):
    if len(test_records) < size:
        raise ValueError("Not enough filtered test records for the required frozen subset")
    path = Path(data_dir) / f"frozen_test_{size}_seed{seed}.json"
    fingerprint = records_fingerprint(test_records)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("test_fingerprint") != fingerprint or len(payload["records"]) != size:
            raise ValueError(f"Frozen subset differs from the current data: {path}")
        return payload["records"], path
    chosen = random.Random(seed).sample(test_records, size)
    payload = {"seed": seed, "test_fingerprint": fingerprint, "records": chosen}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return chosen, path


def describe_data(splits, vocab, cfg, info):
    details = dict(info)
    details["vocabulary_size"] = len(vocab)
    details["tokenizer"] = vocab.to_dict()["tokenizer"]
    details["split_diagnostics"] = {}
    for split, records in splits.items():
        answer_tokens = [token for row in records for token in tokenize(row["correct_answer"])]
        unknown = sum(token not in vocab.stoi for token in answer_tokens)
        details["split_diagnostics"][split] = {
            "answer_unknown_token_rate": unknown / max(1, len(answer_tokens)),
            "source_truncated": sum(len(vocab.encode(format_prompt(row))) > cfg.max_source_tokens - 2 for row in records),
            "answer_truncated": sum(len(vocab.encode(row["correct_answer"])) > cfg.max_answer_tokens - 1 for row in records),
        }
    return details
