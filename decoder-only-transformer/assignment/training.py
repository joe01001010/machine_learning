"""Scratch-model training and autoregressive evaluation for the assignment.

The validation loss selects checkpoints. Test answers are used only for final
evaluation. Resume files are tied to the complete configuration, vocabulary,
record contents, and implementation fingerprint.
"""

from contextlib import nullcontext
import csv
from dataclasses import asdict, is_dataclass
from functools import partial
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import collate_examples, encode_prompt, encode_record, format_prompt
from .metrics import score_predictions
from .models import build_model


def _jsonable(value):
    return json.loads(json.dumps(value, default=str, sort_keys=True))


def _config_dict(cfg):
    if is_dataclass(cfg):
        return _jsonable(asdict(cfg))
    return _jsonable(vars(cfg))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str),
                         encoding="utf-8")
    temporary.replace(path)


def _save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _fingerprint(cfg, vocab, groups, architecture, depth):
    digest = hashlib.sha256()
    digest.update(json.dumps({"config": _config_dict(cfg), "vocabulary": vocab.to_dict(),
                              "architecture": architecture, "depth": depth},
                             sort_keys=True, default=str).encode())
    for group_name, records in groups.items():
        digest.update(group_name.encode())
        for row in records:
            digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8"))
    for name in ("training.py", "models.py", "data.py", "metrics.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _precision(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _autocast(device, dtype):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _model_inputs(batch, device):
    return {key: value.to(device, non_blocking=device.type == "cuda")
            for key, value in batch.items() if key != "labels"}


def _loss_pass(model, loader, device, dtype, optimizer=None, scaler=None, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    context = nullcontext() if training else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(loader):
            labels = batch["labels"].to(device, non_blocking=device.type == "cuda")
            token_count = int(labels.ne(-100).sum().item())
            if not token_count:
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _autocast(device, dtype):
                logits = model(**_model_inputs(batch, device))
                loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                           labels.reshape(-1), ignore_index=-100,
                                           reduction="sum")
                loss = loss_sum / token_count
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; reduce learning rate or inspect inputs.")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            total_loss += float(loss_sum.detach().item())
            total_tokens += token_count
            if training and (batch_index + 1) % 50 == 0:
                print(f"  batch {batch_index + 1}/{len(loader)}; "
                      f"token loss {total_loss / total_tokens:.4f}", flush=True)
    if not total_tokens:
        raise ValueError("No supervised answer tokens in this data split.")
    return total_loss / total_tokens


def _pad_prompts(prompts, pad_id, device):
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for index, prompt in enumerate(prompts):
        ids[index, :len(prompt)] = torch.tensor(prompt, dtype=torch.long, device=device)
        mask[index, :len(prompt)] = True
    return ids, mask


def evaluate_predictions(model, records, vocab, cfg, architecture, device):
    """Generate from questions and support only; no gold answer is fed to generation."""
    model.eval()
    predictions = []
    batch_size = int(getattr(cfg, "eval_batch_size", 8))
    dtype = _precision(device)
    _sync(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            rows = records[start:start + batch_size]
            prompts = [encode_prompt(row, vocab, cfg, architecture) for row in rows]
            ids, mask = _pad_prompts(prompts, vocab.pad_id, device)
            with _autocast(device, dtype):
                generated = model.generate(ids, mask, max_new_tokens=cfg.max_new_tokens,
                                           eos_id=vocab.eos_id, bos_id=vocab.bos_id,
                                           pad_id=vocab.pad_id)
            for row, output_ids in zip(rows, generated):
                if isinstance(output_ids, torch.Tensor):
                    output_ids = output_ids.tolist()
                source_ids = vocab.encode(format_prompt(row))
                answer_ids = vocab.encode(row["correct_answer"])
                predictions.append({**row, "prediction": vocab.decode(output_ids),
                                    "generated_ids": output_ids,
                                    "source_unknown_ratio": (source_ids.count(vocab.unk_id)
                                                             / max(1, len(source_ids))),
                                    "answer_unknown_tokens": answer_ids.count(vocab.unk_id),
                                    "source_truncated": len(source_ids) > cfg.max_source_tokens - 2,
                                    "answer_truncated_during_training": len(answer_ids) > cfg.max_answer_tokens - 1,
                                    "support_word_count": len(row["support"].split()),
                                    "support_sentence_count": max(1, row["support"].count("."))})
            if (start // batch_size + 1) % 20 == 0:
                print(f"  generated {len(predictions)}/{len(records)} answers", flush=True)
    _sync(device)
    return predictions, time.perf_counter() - started


def run_scratch_experiment(cfg, vocab, train_records, val_records, test_records,
                           architecture, depth, device, output_dir):
    if not train_records or not val_records or not test_records:
        raise ValueError("Training, validation, and test records must all be nonempty.")
    if cfg.epochs < 1:
        raise ValueError("epochs must be at least 1.")
    device = torch.device(device)
    name = f"{architecture}_{depth}"
    directory = Path(output_dir) / "scratch" / name
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    best_path = directory / "best.pt"
    latest_path = directory / "latest.pt"
    fingerprint = _fingerprint(cfg, vocab, {"train": train_records, "validation": val_records,
                                           "test": test_records}, architecture, depth)
    resume = bool(getattr(cfg, "resume", True))
    if resume and result_path.exists() and best_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("fingerprint") == fingerprint and result.get("complete"):
            print(f"Reusing completed {name} (matching configuration and data).", flush=True)
            return result
    if resume and latest_path.exists():
        metadata = torch.load(latest_path, map_location="cpu", weights_only=False)
        if metadata.get("fingerprint") != fingerprint:
            raise ValueError(f"{latest_path} belongs to different settings/data/code. "
                             "Use a new output directory or disable resume.")
        del metadata

    print(f"\nTraining {name}: {len(train_records)} train, {len(val_records)} validation, "
          f"{len(test_records)} test examples on {device}.", flush=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    train_examples = [encode_record(row, vocab, cfg, architecture) for row in train_records]
    val_examples = [encode_record(row, vocab, cfg, architecture) for row in val_records]
    collate = partial(collate_examples, pad_id=vocab.pad_id)
    val_loader = DataLoader(val_examples, batch_size=cfg.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=0,
                            pin_memory=device.type == "cuda")
    model = build_model(cfg, vocab, architecture, depth).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    dtype = _precision(device)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    history = []
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    next_epoch = 1

    try:
        if resume and latest_path.exists():
            state = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            scaler.load_state_dict(state["scaler_state"])
            history = state["history"]
            best_val, best_epoch = state["best_val_loss"], state["best_epoch"]
            bad_epochs, next_epoch = state["bad_epochs"], state["next_epoch"]
            torch.set_rng_state(state["torch_rng"].cpu())
            if device.type == "cuda" and state.get("cuda_rng"):
                torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
            del state
            print(f"  resumed at epoch {next_epoch}", flush=True)

        for epoch in range(next_epoch, cfg.epochs + 1):
            if bad_epochs >= max(1, cfg.patience):
                break
            generator = torch.Generator().manual_seed(cfg.seed + epoch)
            train_loader = DataLoader(train_examples, batch_size=cfg.batch_size, shuffle=True,
                                      collate_fn=collate, num_workers=0, generator=generator,
                                      pin_memory=device.type == "cuda")
            _sync(device)
            started = time.perf_counter()
            train_loss = _loss_pass(model, train_loader, device, dtype, optimizer, scaler,
                                    cfg.grad_clip)
            _sync(device)
            train_seconds = time.perf_counter() - started
            started = time.perf_counter()
            val_loss = _loss_pass(model, val_loader, device, dtype)
            _sync(device)
            val_seconds = time.perf_counter() - started
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "seconds": train_seconds, "validation_seconds": val_seconds})
            improved = val_loss < best_val
            if improved:
                best_val, best_epoch, bad_epochs = val_loss, epoch, 0
                _save_checkpoint(best_path, {"fingerprint": fingerprint,
                                             "model_state": model.state_dict(),
                                             "config": _config_dict(cfg),
                                             "vocabulary": vocab.to_dict(),
                                             "architecture": architecture, "depth": depth,
                                             "epoch": epoch, "val_loss": val_loss})
            else:
                bad_epochs += 1
            _save_checkpoint(latest_path, {"fingerprint": fingerprint,
                                           "model_state": model.state_dict(),
                                           "optimizer_state": optimizer.state_dict(),
                                           "scaler_state": scaler.state_dict(),
                                           "history": history, "best_val_loss": best_val,
                                           "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                                           "next_epoch": epoch + 1,
                                           "torch_rng": torch.get_rng_state(),
                                           "cuda_rng": (torch.cuda.get_rng_state_all()
                                                        if device.type == "cuda" else None)})
            _write_json(directory / "history.json", history)
            with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
            print(f"  epoch {epoch}: train={train_loss:.4f}, validation={val_loss:.4f}, "
                  f"training seconds={train_seconds:.1f}" + (" [best]" if improved else ""),
                  flush=True)

        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        del checkpoint
        predictions, generation_seconds = evaluate_predictions(
            model, test_records, vocab, cfg, architecture, device)
        result = {"name": name, "architecture": architecture, "depth": depth,
                  "parameters": parameters, "history": history,
                  "metrics": score_predictions(predictions), "predictions": predictions,
                  "best_val_loss": best_val, "best_epoch": best_epoch,
                  "checkpoint_path": str(best_path.resolve()),
                  "generation_seconds": generation_seconds,
                  "training_seconds": sum(row["seconds"] for row in history),
                  "mean_epoch_seconds": sum(row["seconds"] for row in history) / len(history),
                  "train_count": len(train_records), "validation_count": len(val_records),
                  "test_count": len(test_records), "precision": str(dtype or torch.float32),
                  "fingerprint": fingerprint, "complete": True,
                  "mode": getattr(cfg, "mode", "full")}
        _write_json(directory / "predictions.json", predictions)
        _write_json(result_path, result)
        print(f"  {name} test: EM={result['metrics']['exact_match']:.4f}, "
              f"ROUGE-L={result['metrics']['rouge_l']:.4f}", flush=True)
        return result
    finally:
        del model, optimizer, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
