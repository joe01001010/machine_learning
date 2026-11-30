"""Run the homework from data preparation through the generated experiment paper.

PyCharm: Run this file for the full experiment. For a short integration run,
set the run configuration's Parameters to --smoke.
"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
import time

import torch

from assignment.config import load_config
from assignment.data import Vocabulary, describe_data, freeze_test_subset, load_sciq

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)


def choose_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select this project's CUDA PyTorch interpreter in PyCharm, "
                           "or use --device cpu for a CPU run.")
    if requested != "auto":
        return torch.device(requested)
    index = next((i for i in range(torch.cuda.device_count())
                  if "5080" in torch.cuda.get_device_name(i)), 0)
    return torch.device(f"cuda:{index}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "experiment_config.json")
    parser.add_argument("--smoke", action="store_true", help="Small, explicitly labelled integration experiment")
    parser.add_argument("--stage", choices=["all", "scratch", "llm", "agents", "report"], default="all")
    parser.add_argument("--device", default="auto", help="auto prefers RTX 5080; alternatively cpu or cuda:N")
    parser.add_argument("--output", type=Path, help="Override the run directory")
    return parser.parse_args()


def main():
    args = arguments()
    cfg = load_config(args.config, args.smoke)
    device = choose_device(args.device)
    print(f"Mode: {cfg.mode.upper()} | Stage: {args.stage} | Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
        torch.set_float32_matmul_precision("high")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    # Keep large model downloads in the project instead of a global account cache.
    cache_dir = ROOT / "data" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    splits, info = load_sciq(ROOT / "data")
    vocab = Vocabulary.from_records(splits["train"])
    subset, subset_path = freeze_test_subset(splits["test"], ROOT / "data", cfg.pipeline_size, cfg.seed)
    train_records = splits["train"][:cfg.train_limit] if cfg.train_limit else splits["train"]
    val_records = splits["validation"][:cfg.val_limit] if cfg.val_limit else splits["validation"]
    # Smoke comparisons all use the SAME five records from the frozen subset.
    test_records = subset[:cfg.test_limit] if cfg.test_limit else splits["test"]
    pipeline_records = subset[:cfg.test_limit] if cfg.test_limit else subset
    run_dir = (args.output or ROOT / "runs" / f"{cfg.mode}_{cfg.fingerprint()}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest and manifest.get("config") != cfg.to_dict():
        raise ValueError("This output folder belongs to different settings. Choose another --output folder.")
    data_info = describe_data(splits, vocab, cfg, info)
    data_info.update({"frozen_subset_path": str(subset_path.resolve()), "frozen_subset_count": len(subset),
                      "active_counts": {"train": len(train_records), "validation": len(val_records),
                                        "test": len(test_records), "pipeline": len(pipeline_records)},
                      "test_ids": [row["id"] for row in test_records],
                      "pipeline_ids": [row["id"] for row in pipeline_records],
                      "architecture_interpretation": "Both interpretations of the conflicting handout are implemented: "
                          "decoder-only depths 2/4/6, and encoder-decoder 2+2/4+4/6+6 with cross-attention. "
                          "The extra architecture is an explicit comparison, not a silent substitution.",
                      "environment": {"python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                                      "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                      "packages": {name: version(name) for name in ("numpy", "transformers", "accelerate", "matplotlib", "reportlab", "tokenizers", "huggingface-hub", "safetensors")}}})
    manifest.update({"config": cfg.to_dict(), "data": data_info, "status": "running", "last_stage": args.stage})
    write_json(manifest_path, manifest)
    write_json(run_dir / "config.json", cfg.to_dict())
    write_json(run_dir / "data_info.json", data_info)
    vocab.save(run_dir / "vocabulary.json")
    print("Filtered splits:", {key: value["filtered"] for key, value in info["counts"].items()}, flush=True)
    print("Active records:", data_info["active_counts"], flush=True)
    print("Output:", run_dir, flush=True)

    summary_path = run_dir / "results.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "scratch": [], "llm": {}, "pipeline": None}
    started = time.perf_counter()
    try:
        if args.stage in {"all", "scratch"}:
            from assignment.training import run_scratch_experiment
            results = {row["name"]: row for row in summary["scratch"]}
            for architecture in cfg.architectures:
                for depth in cfg.depths:
                    result = run_scratch_experiment(cfg, vocab, train_records, val_records, test_records,
                                                    architecture, depth, device, run_dir)
                    results[result["name"]] = result
                    summary["scratch"] = list(results.values())
                    write_json(summary_path, summary)
            # Test metrics NEVER select the winning checkpoint or configuration.
            best = min(summary["scratch"], key=lambda row: row["best_val_loss"])
            summary["best_scratch"] = {"name": best["name"], "selection": "minimum validation loss",
                                        "best_val_loss": best["best_val_loss"]}
            write_json(summary_path, summary)

        if args.stage in {"all", "llm", "agents"}:
            from assignment.llm import LocalLLM, run_agent_pipeline, run_llm_benchmarks
            llm = LocalLLM(cfg, device, cache_dir)
            try:
                if args.stage in {"all", "llm"}:
                    summary["llm"] = run_llm_benchmarks(cfg, device, train_records, test_records,
                                                         run_dir, cache_dir, llm=llm)
                    write_json(summary_path, summary)
                if args.stage in {"all", "agents"}:
                    summary["pipeline"] = run_agent_pipeline(cfg, llm, pipeline_records, run_dir)
                    write_json(summary_path, summary)
            finally:
                llm.close()

        from assignment.report import generate_report
        report_path = generate_report(cfg, run_dir, summary["scratch"], summary["llm"],
                                      summary["pipeline"], data_info)
        expected_scratch = {f"{arch}_{depth}" for arch in cfg.architectures for depth in cfg.depths}
        present_scratch = {row["name"] for row in summary["scratch"]}
        expected_ids = set(data_info["test_ids"])
        def evaluated_same_test(result):
            rows = result.get("predictions", [])
            return (len(rows) == len(test_records) and {row["id"] for row in rows} == expected_ids)
        scratch_complete = (expected_scratch <= present_scratch
                            and all(evaluated_same_test(row) for row in summary["scratch"]))
        llm_complete = all(evaluated_same_test(summary["llm"].get(name, {}))
                           for name in ("zero_shot", "few_shot"))
        pipeline_rows = (summary["pipeline"] or {}).get("predictions", [])
        pipeline_complete = (len(pipeline_rows) == len(pipeline_records)
                             and {row["id"] for row in pipeline_rows} == set(data_info["pipeline_ids"])
                             and all(len(row.get("trace", [])) == 3 for row in pipeline_rows)
                             and len(pipeline_rows) >= cfg.trace_examples)
        completed = scratch_complete and llm_complete and pipeline_complete
        manifest.update({"status": "complete" if completed else "partial", "elapsed_seconds_this_invocation": time.perf_counter() - started,
                         "report_path": str(report_path), "smoke_not_assignment_results": cfg.mode == "smoke"})
        write_json(manifest_path, manifest)
        print(f"\nFinished ({cfg.mode}, {manifest['status']}). Report: {report_path}", flush=True)
        if cfg.mode == "smoke":
            print("This is a limited integration run, not the full assignment experiment. Run without --smoke for full results.")
    except BaseException as error:
        manifest.update({"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         "error": f"{type(error).__name__}: {error}"})
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
