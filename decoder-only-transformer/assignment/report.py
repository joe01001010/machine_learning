"""Write an evidence-based results paper and figures from completed experiment records."""

import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import textwrap

from .metrics import normalize_answer, per_sample_scores


def _number(value, places=4):
    return "not measured" if value is None else f"{float(value):.{places}f}"


def _percent(value):
    return "not measured" if value is None else f"{100 * float(value):.2f}%"


def _result_list(results):
    if isinstance(results, dict):
        return [value for value in results.values() if isinstance(value, dict)
                and "metrics" in value]
    return [value for value in (results or []) if isinstance(value, dict)]


def _usage(result):
    result = result or {}
    explicit = result.get("usage", result.get("overhead", {})) or {}
    aliases = {"calls": ("calls", "inference_calls", "total_calls"),
               "input_tokens": ("input_tokens", "prompt_tokens"),
               "output_tokens": ("output_tokens", "generated_tokens", "completion_tokens"),
               "seconds": ("seconds", "inference_seconds", "generation_seconds")}
    usage = {}
    for name, keys in aliases.items():
        found = next((explicit[key] for key in keys if key in explicit), None)
        if found is None:
            found = next((result[key] for key in keys if key in result), None)
        if found is None:
            values = [next((row[key] for key in keys if key in row), None)
                      for row in result.get("predictions", [])]
            measured = [value for value in values if value is not None]
            found = sum(measured) if measured else None
        usage[name] = found
    return usage


def _traces(result):
    if not result:
        return []
    traces = result.get("traces", result.get("trace_examples", []))
    if not traces:
        traces = [row for row in result.get("predictions", []) if row.get("trace")]
    if isinstance(traces, str):
        path = Path(traces)
        traces = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if isinstance(traces, dict):
        traces = list(traces.values())
    return [trace for trace in traces if isinstance(trace, dict)]


def _public_trace_view(trace):
    """Retain every actual prompt/response while omitting duplicate cache representations."""
    public = {key: value for key, value in trace.items() if key != "trace"}
    public["trace"] = []
    for step in trace.get("trace", []):
        shown = {key: value for key, value in step.items() if key != "completion"}
        completion = step.get("completion", {})
        shown["exact_rendered_prompt"] = completion.get(
            "rendered_prompt", completion.get("effective_messages", completion.get("messages")))
        shown["raw_response"] = completion.get("raw_text", completion.get("text"))
        shown["usage"] = {key: completion.get(key) for key in
                          ("input_tokens", "output_tokens", "calls", "seconds", "finish_reason", "prompt_budget")}
        public["trace"].append(shown)
    return public


def _plot_results(directory, scratch_results):
    if not scratch_results:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for result in scratch_results:
        history = result.get("history", [])
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history],
                     marker="o", label=result["name"])
        axes[1].plot(epochs, [row["val_loss"] for row in history],
                     marker="o", label=result["name"])
    for axis, title in zip(axes, ("Training answer-token loss", "Validation answer-token loss")):
        axis.set(title=title, xlabel="Epoch", ylabel="Cross-entropy (nats)")
        measured_epochs = sorted({row["epoch"] for result in scratch_results
                                  for row in result.get("history", [])})
        if measured_epochs:
            axis.set_xticks(measured_epochs[::max(1, len(measured_epochs) // 12)])
            if len(measured_epochs) == 1:
                axis.set_xlim(measured_epochs[0] - .5, measured_epochs[0] + .5)
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    figure.savefig(directory / "learning_curves.png", dpi=180)
    figure.savefig(directory / "learning_curves.svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    names = [row["name"] for row in scratch_results]
    counts = [row.get("parameters", 0) / 1_000_000 for row in scratch_results]
    axis.bar(names, counts, color="#2563a6")
    axis.set(ylabel="Trainable parameters (millions)", title="Scratch model parameter comparison")
    axis.tick_params(axis="x", labelrotation=25)
    figure.savefig(directory / "parameter_counts.png", dpi=180)
    figure.savefig(directory / "parameter_counts.svg")
    plt.close(figure)
    return ["learning_curves.png", "parameter_counts.png"]


def _plot_architecture(directory, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    figure, axes = plt.subplots(1, 2, figsize=(9, 7), constrained_layout=True)

    def box(axis, x, y, width, height, text, color="#e8f0fb"):
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.025",
                                     facecolor=color, edgecolor="#274664", linewidth=1))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=10)

    def arrow(axis, start, end):
        axis.annotate("", xy=end, xytext=start,
                      arrowprops={"arrowstyle": "->", "color": "#274664", "lw": 1.3})

    for axis in axes:
        axis.set(xlim=(0, 10), ylim=(0, 12))
        axis.axis("off")
    axis = axes[0]
    axis.set_title("Decoder-only: N causal blocks", fontsize=10)
    box(axis, 1, .3, 8, 1.15, "question + support + answer marker\nthen answer prefix")
    arrow(axis, (5, 1.5), (5, 2.1))
    box(axis, 1, 2.1, 8, 1, "Token embeddings + sinusoidal positions")
    arrow(axis, (5, 3.15), (5, 3.8))
    box(axis, 1, 3.8, 8, 3.2,
        "Causal self-attention (8 heads)\nAdd + LayerNorm\n"
        "Feed-forward (ReLU)\nAdd + LayerNorm\nRepeat N = "
        + ", ".join(map(str, cfg.depths)))
    arrow(axis, (5, 7.05), (5, 7.8))
    box(axis, 1, 7.8, 8, 1.1, "Vocabulary projection -> next-token logits")
    arrow(axis, (5, 8.95), (5, 9.7))
    box(axis, 1, 9.7, 8, 1.3, "Answer-token cross-entropy only\nGreedy generation ends at <eos>")

    axis = axes[1]
    axis.set_title("Encoder-decoder: N encoders + N decoders", fontsize=10)
    box(axis, .1, .3, 4.5, 1.1, "question + support")
    box(axis, 5.4, .3, 4.5, 1.1, "<bos> + answer prefix")
    arrow(axis, (2.35, 1.45), (2.35, 2))
    arrow(axis, (7.65, 1.45), (7.65, 2))
    box(axis, .1, 2, 4.5, 1, "Embeddings + positions")
    box(axis, 5.4, 2, 4.5, 1, "Embeddings + positions")
    arrow(axis, (2.35, 3.05), (2.35, 3.7))
    arrow(axis, (7.65, 3.05), (7.65, 3.7))
    box(axis, .1, 3.7, 4.5, 3.2,
        "Encoder x N\nBidirectional self-attn\nAdd + LayerNorm\nFFN + Add + LayerNorm\nOutput: encoder memory")
    box(axis, 5.4, 3.7, 4.5, 3.2,
        "Decoder x N\nCausal self-attn\nCross-attn to encoder\nFFN\nAdd + LayerNorm\nafter each sublayer")
    arrow(axis, (4.65, 5.3), (5.35, 5.3))
    arrow(axis, (7.65, 6.95), (7.65, 7.8))
    box(axis, 5.4, 7.8, 4.5, 1.1, "Vocabulary projection")
    arrow(axis, (7.65, 8.95), (7.65, 9.7))
    box(axis, 5.4, 9.7, 4.5, 1.3, "Answer loss / generation")
    figure.suptitle(f"d_model={cfg.embedding_dim}, heads={cfg.num_heads}, "
                   f"FFN width={cfg.hidden_dim}; padding masked throughout", fontsize=11)
    figure.savefig(directory / "architectures.png", dpi=180)
    figure.savefig(directory / "architectures.svg")
    plt.close(figure)
    return "architectures.png"


def _paired_errors(best, llm_results):
    if not best:
        return []
    scratch = {str(row["id"]): row for row in best.get("predictions", [])}
    cases = []
    seen = set()
    for baseline in llm_results:
        for row in baseline.get("predictions", []):
            identifier = str(row["id"])
            old = scratch.get(identifier)
            if old is None or identifier in seen:
                continue
            gold = row["correct_answer"]
            if (per_sample_scores(old["prediction"], gold)["exact_match"] == 0
                    and per_sample_scores(row["prediction"], gold)["exact_match"] == 1):
                seen.add(identifier)
                cases.append({"id": identifier, "question": row["question"],
                              "support": row["support"], "correct_answer": gold,
                              "scratch_prediction": old["prediction"],
                              "llm_prediction": row["prediction"],
                              "llm_name": baseline.get("name", "LLM"),
                              "answer_unknown_tokens": old.get("answer_unknown_tokens"),
                              "source_unknown_ratio": old.get("source_unknown_ratio"),
                              "source_truncated": old.get("source_truncated"),
                              "support_word_count": old.get("support_word_count", len(row["support"].split())),
                              "support_sentence_count": old.get("support_sentence_count", max(1, row["support"].count(".")))})
    return sorted(cases, key=lambda row: (row["answer_unknown_tokens"] or 0,
                                          row["support_word_count"]), reverse=True)


def _build_sections(cfg, scratch, baselines, pipeline, data_info, images):
    sections = []
    best = min(scratch, key=lambda row: row["best_val_loss"]) if scratch else None
    all_results = scratch + baselines + ([pipeline] if pipeline and "metrics" in pipeline else [])
    smoke = getattr(cfg, "mode", "full") != "full"
    measured_depths = {(row.get("architecture"), row.get("depth")) for row in scratch}
    expected_depths = {(architecture, depth) for architecture in cfg.architectures for depth in (2, 4, 6)}
    baseline_names = {row.get("name") for row in baselines}
    compared_id_sets = [set(str(pred["id"]) for pred in row.get("predictions", []))
                        for row in scratch + baselines]
    same_test_ids = bool(compared_id_sets) and all(ids == compared_id_sets[0] for ids in compared_id_sets)
    pipeline_measured = (pipeline or {}).get("metrics", {}).get("count", 0)
    checks = [
        ["Requested 2/4/6 depths for each configured scratch family", expected_depths <= measured_depths],
        ["Zero-shot and three-shot pretrained baselines", {"zero_shot", "few_shot"} <= baseline_names],
        ["Scratch and pretrained baselines use the same test IDs", same_test_ids],
        ["Frozen 100-question pipeline evaluation", pipeline_measured == 100],
        ["At least five complete public traces", len(_traces(pipeline)) >= 5],
    ]
    incomplete = smoke or not all(passed for _, passed in checks)
    title = "Architectural Depth and Evidence-Grounded Scientific Question Answering"
    status = ("SMOKE RUN: reduced data/depth/epochs; these are verification results, "
              "not the completed assignment experiment." if smoke else
              "Results generated from the recorded run. Review interpretation before submission.")
    if incomplete and not smoke:
        status += " Some required experiment stages are missing; this report is incomplete."
    sections.append({"title": "Run status", "paragraphs": [status,
        "Generated at " + datetime.now(timezone.utc).isoformat(timespec="seconds") + ". "
        "The tables below contain measured results only. Missing measurements are identified explicitly."],
        "table": {"headers": ["Requirement coverage", "Status"],
                  "rows": [[requirement, "Measured" if passed else "Incomplete"]
                           for requirement, passed in checks]}})
    sections.append({"title": "Abstract", "paragraphs": [
        "This experiment compares scratch-trained Transformer architectures and depth configurations on SciQ "
        "generative reading comprehension, evaluates a compact pretrained model under zero-shot and three-shot "
        "prompting, and audits answers with a three-agent evidence and linguistic verification pipeline. "
        "All systems are evaluated against the same held-out answers using normalized Exact Match and token "
        "ROUGE-L F1. Validation loss selects the scratch checkpoint and best configuration; test answers do not "
        "select checkpoints or few-shot demonstrations."]})
    sections.append({"title": "1. Data and experimental protocol", "paragraphs": [
        "SciQ's official training, validation, and test splits are retained. Rows whose support passage is empty "
        "or whitespace are removed. Inputs use question: <question> context: <support>; the target is the "
        "correct answer text. Incorrect multiple-choice alternatives are not supplied to the models.",
        "The scratch tokenizer separates words and punctuation while preserving case. Its vocabulary is fit "
        "on training questions, support passages, and answers only. Special tokens mark padding, sequence "
        "boundaries, and the answer boundary. Decoder-only loss is applied to answer tokens and EOS; "
        "encoder-decoder loss uses shifted answer targets. Padding targets are excluded from the token mean.",
        f"Source and answer budgets are {cfg.max_source_tokens} and {cfg.max_answer_tokens} tokens. "
        "Recorded truncation and unknown-token diagnostics are included below. A seeded, frozen 100-question "
        "test subset is used for the agent experiment; a smoke run evaluates a reduced part of that frozen subset.",
        "Exact Match compares lowercase word tokens after removing English articles; punctuation and "
        "whitespace serve as token boundaries. ROUGE-L is LCS token F1 on those same canonical tokens, "
        "without stemming. This explicitly documented convention is used for every model and reference. "
        "Metrics in the unified table are percentages."],
        "pre": [json.dumps(data_info, indent=2, ensure_ascii=False, default=str)]})
    sections.append({"title": "2. Architecture and implementation", "paragraphs": [
        "The handout calls the custom model decoder-only while also requiring encoder/decoder stacks and "
        "cross-attention. This program supports both interpretations explicitly. A decoder-only depth N has "
        "N causal self-attention blocks; an encoder-decoder depth N has N encoder blocks and N decoder blocks "
        "with encoder-decoder cross-attention. Each configured family is evaluated at the requested depths. "
        "All measured configurations are reported rather than silently treating the ambiguous four-model "
        "wording as a different architecture.",
        f"The embedding width is fixed at {cfg.embedding_dim}, with {cfg.num_heads} attention heads and "
        f"feed-forward width {cfg.hidden_dim}. Attention projections, scaled dot-product attention, causal "
        "and padding masks, sinusoidal positions, residual connections, post-layer normalization, and ReLU "
        "feed-forward sublayers are implemented directly in PyTorch. High-level Transformer or multi-head "
        "attention wrappers are not used.",
        f"AdamW uses learning rate {cfg.learning_rate}, weight decay {cfg.weight_decay}, batch size "
        f"{cfg.batch_size}, and gradient clipping at {cfg.grad_clip}. At most {cfg.epochs} epochs are trained "
        f"with patience {cfg.patience} for validation-loss early stopping. The selected checkpoint has the "
        "lowest measured validation answer-token loss. Supported CUDA hardware uses mixed precision; "
        "the actual precision is recorded with each scratch result. Epoch training time is synchronized on the GPU "
        "and excludes validation and test generation. Generation is autoregressive and ends at EOS or its budget."],
        "images": [images["architecture"]]})

    headers = ["System", "N", "EM", "ROUGE-L", "Parameters", "Mean epoch s"]
    table_rows = []
    for row in all_results:
        metrics = row.get("metrics", {})
        table_rows.append([row.get("name", "agent_pipeline"), metrics.get("count", "not measured"),
                           _percent(metrics.get("exact_match")), _percent(metrics.get("rouge_l")),
                           row.get("parameters", "not measured"),
                           _number(row.get("mean_epoch_seconds"), 2)])
    if not table_rows:
        table_rows.append(["No completed measurements", "-", "-", "-", "-", "-"])
    best_text = (f"The scratch configuration selected by validation loss is {best['name']} "
                 f"(validation loss {_number(best['best_val_loss'])}, epoch {best.get('best_epoch', '?')}). "
                 "Test metrics are reported after this selection." if best else
                 "No scratch configuration has been measured, so none is selected as best.")
    sections.append({"title": "3. Unified results and depth comparison", "paragraphs": [best_text],
                     "table": {"headers": headers, "rows": table_rows},
                     "images": images["curves"]})
    depth_comments = []
    for architecture in sorted({row.get("architecture", "") for row in scratch}):
        rows = sorted([row for row in scratch if row.get("architecture") == architecture],
                      key=lambda row: row.get("depth", 0))
        if len(rows) < 2:
            depth_comments.append(f"{architecture}: only {len(rows)} depth was measured; a depth trend cannot be inferred.")
        else:
            shallow, deep = rows[0], rows[-1]
            depth_comments.append(
                f"{architecture}: increasing depth from {shallow['depth']} to {deep['depth']} changes parameters "
                f"from {shallow['parameters']:,} to {deep['parameters']:,}, mean training seconds per epoch "
                f"from {_number(shallow.get('mean_epoch_seconds'), 2)} to {_number(deep.get('mean_epoch_seconds'), 2)}, "
                f"and test EM from {_percent(shallow['metrics']['exact_match'])} to "
                f"{_percent(deep['metrics']['exact_match'])}. Inspect the loss curves for optimization and "
                "generalization differences; a single seed does not establish statistical significance.")
    sections.append({"title": "Depth analysis", "paragraphs": depth_comments or ["No depth measurements are available."]})

    usage_rows = []
    for row in baselines + ([pipeline] if pipeline else []):
        measured = _usage(row)
        usage_rows.append([row.get("name", "agent_pipeline")]
                          + [measured.get(key) if measured.get(key) is not None else "not measured"
                             for key in ("calls", "input_tokens", "output_tokens", "seconds")])
    sections.append({"title": "4. Pretrained baseline and grounding analysis", "paragraphs": [
        f"The configured pretrained model is {cfg.llm_model}. Zero-shot and three-shot prompts request a "
        "concise answer supported strictly by the supplied passage. Demonstrations come from the training "
        "split only. The model, revision, decoding settings, context limits, prompt/output counts, and raw "
        "predictions are retained with experiment artifacts. The same test IDs used for scratch evaluation "
        "are used for these baselines. No correctness claim is inferred from agreement alone.",
        "The cases below identify measured scratch failures where a pretrained baseline exactly matches "
        "the reference. Unknown-answer tokens and passage length/sentence counts are diagnostics for "
        "vocabulary coverage and syntactic burden. They are proxies for case selection, not proof of the "
        "cause of an error; linguistic and evidential interpretations should be reviewed against the quoted data."],
        "table": {"headers": ["System", "Calls", "Input tokens", "Output tokens", "Seconds"],
                  "rows": usage_rows or [["Not measured", "-", "-", "-", "-"]]}})
    cases = _paired_errors(best, baselines)
    for index, case in enumerate(cases[:5], 1):
        sections.append({"title": f"Paired error example {index}: {case['id']}", "paragraphs": [
            "Question: " + case["question"], "Support: " + case["support"],
            "Reference: " + case["correct_answer"], "Scratch output: " + case["scratch_prediction"],
            f"{case['llm_name']} output: {case['llm_prediction']}",
            f"The scratch prediction fails normalized EM while the baseline matches. The reference has "
            f"{case.get('answer_unknown_tokens', 'unmeasured')} unknown scratch-vocabulary token(s). "
            f"The passage contains {case['support_word_count']} whitespace-delimited words and approximately "
            f"{case['support_sentence_count']} period-delimited sentences. The scratch source truncation flag is "
            f"{case.get('source_truncated', 'unmeasured')}. This is a candidate for reviewing "
            "vocabulary limitations, technical terminology, and syntactic relations in the actual outputs."]})
    if not cases:
        sections.append({"title": "Paired error examples", "paragraphs": [
            "No measured case met the scratch-failure / pretrained-exact-match criterion in this run. "
            "No illustrative success or failure has been invented."]})

    traces = _traces(pipeline)
    pipeline_count = (pipeline or {}).get("metrics", {}).get("count", 0)
    correction_info = (pipeline or {}).get("correction_summary", (pipeline or {}).get("corrections", {}))
    sections.append({"title": "5. Three-agent collaborative verification", "paragraphs": [
        "Agent 1 proposes an answer and quotes supporting evidence. Agent 2 audits coreference/anaphora, "
        "negation/modal/quantifier scope, terminology/hyponym precision, and strict entailment. Agent 3 "
        "reviews the original question and passage alongside the candidate and audit, then upholds or revises "
        "the answer. The saved traces contain the actual prompts, public structured audits, and responses, "
        "not fabricated hidden reasoning. Each appendix trace retains every exact rendered prompt and raw "
        "response, with duplicate cache representations omitted. Full machine-readable records are also saved "
        "in agent_all_traces.jsonl and agent_trace_examples.json. Exact quoted evidence is checked against the passage; this check "
        "alone does not establish entailment.",
        f"This run measured {pipeline_count} of the required frozen 100 questions. "
        + ("The full subset has been evaluated." if pipeline_count == 100 else
           "The required 100-question evaluation is not yet complete in this report."),
        "Correction categories summarize recorded audits for changed answers and may overlap. Model "
        "audits and corrections can themselves be wrong; the pipeline is an evaluated mitigation, not "
        "a guarantee that hallucinations have been eliminated."],
        "pre": [json.dumps(correction_info, indent=2, ensure_ascii=False, default=str)]})
    if isinstance(correction_info, dict) and correction_info.get("categories"):
        changed_count = correction_info.get("changed_answers", 0)
        correction_rows = []
        for category, values in correction_info["categories"].items():
            applied = values.get("applied_edits", 0)
            correction_rows.append([category, values.get("reported", "not measured"), applied,
                                    _percent(applied / changed_count if changed_count else 0),
                                    values.get("em_gains", "not measured"),
                                    values.get("em_losses", "not measured")])
        sections.append({"title": "Correction categories", "paragraphs": [
            f"There were {changed_count} changed answers. Percentages use changed answers as the "
            "denominator, and categories can overlap. With no changed answers, the table reports zero "
            "percent rather than inferring any corrections."],
            "table": {"headers": ["Category", "Reported", "Applied edits", "% of edits", "EM gains", "EM losses"],
                      "rows": correction_rows}})
    if pipeline:
        single = next((row for row in baselines if "zero" in row.get("name", "").lower()),
                      baselines[0] if baselines else None)
        pipeline_usage = _usage(pipeline)
        comparison = {"pipeline": pipeline_usage,
                      "single_pass_baseline": _usage(single) if single else None,
                      "note": "Compare per-question costs when evaluated counts differ."}
        for key in ("calls", "input_tokens", "output_tokens", "seconds"):
            pipeline_value = pipeline_usage.get(key)
            baseline_value = _usage(single).get(key) if single else None
            baseline_count = single.get("metrics", {}).get("count", 0) if single else 0
            if pipeline_value is not None and baseline_value and pipeline_count and baseline_count:
                comparison[f"{key}_per_question_ratio"] = ((pipeline_value / pipeline_count)
                                                           / (baseline_value / baseline_count))
        sections.append({"title": "Inference overhead", "pre": [json.dumps(comparison, indent=2)]})
    for index, trace in enumerate(traces[:cfg.trace_examples], 1):
        sections.append({"title": f"Complete public trace {index}",
                         "pre": [json.dumps(_public_trace_view(trace), indent=2, ensure_ascii=False, default=str)]})
    if len(traces) < 5:
        sections.append({"title": "Trace completeness", "paragraphs": [
            f"Only {len(traces)} measured trace(s) are available. Five complete examples are required; "
            "additional traces will appear after the corresponding real pipeline calls are completed."]})
    sections.append({"title": "6. Limitations and reproducibility", "paragraphs": [
        "The configuration, split IDs, vocabulary, dataset fingerprint, subset seed, checkpoints, training "
        "curves, predictions, prompts, responses, and measured usage accompany this report. Resumption "
        "requires matching settings and data. Checkpoint and best-model selection use validation data only.",
        "A single seed and finite training budget limit conclusions about depth. Source truncation, a word-level "
        "vocabulary, generation limits, normalization choices, and pretrained-data exposure affect the comparison. "
        "The pretrained model may have encountered SciQ during its original training; context-grounded prompting "
        "does not demonstrate absence of memorization. Automated error-category labels require human review.",
        "Review this generated paper, check the five traces against their passages, and add any instructor-specific "
        "architecture clarification and author information before submission."]})
    sections.append({"title": "References", "paragraphs": [
        "Vaswani et al. (2017), Attention Is All You Need. https://arxiv.org/abs/1706.03762",
        "Welbl, Liu, and Gardner (2017), Crowdsourcing Multiple Choice Science Questions. "
        "https://arxiv.org/abs/1707.06209 ; SciQ dataset: https://huggingface.co/datasets/allenai/sciq",
        f"Qwen model card and usage: https://huggingface.co/{cfg.llm_model}",
        "Metric convention: lowercase word-token Exact Match with English article removal and "
        "punctuation/whitespace boundaries, plus token-level ROUGE-L F1 without stemming; "
        "the implementation and exact predictions are provided for reproducibility."]})
    return title, sections, all_results, cases


def _write_html(path, title, sections):
    parts = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width,initial-scale=1'>",
             f"<title>{html.escape(title)}</title>",
             """<style>body{font:16px/1.55 Georgia,serif;color:#17212b;max-width:1080px;margin:36px auto;padding:0 24px}
             h1,h2{font-family:Arial,sans-serif;line-height:1.2}h1{font-size:30px}h2{font-size:22px;margin-top:32px}
             table{border-collapse:collapse;width:100%;font:13px/1.4 Arial,sans-serif;margin:18px 0}th,td{border:1px solid #bdc8d2;padding:8px;text-align:left}th{background:#edf2f8}
             pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:14px;font:11px/1.4 Consolas,monospace}img{max-width:100%;height:auto}
             @media print{body{font-size:10pt;max-width:none;margin:0;padding:0}h1{font-size:20pt}h2{font-size:14pt;break-after:avoid}p{orphans:3;widows:3}thead{display:table-header-group}tr{break-inside:avoid}pre{font-size:7pt}img{max-height:210mm;object-fit:contain}}
             </style><body>""", f"<h1>{html.escape(title)}</h1>"]
    for section in sections:
        parts.append(f"<section><h2>{html.escape(section['title'])}</h2>")
        for paragraph in section.get("paragraphs", []):
            parts.append(f"<p>{html.escape(str(paragraph))}</p>")
        table = section.get("table")
        if table:
            parts.append("<table><thead><tr>" + "".join(f"<th>{html.escape(str(cell))}</th>" for cell in table["headers"]) + "</tr></thead><tbody>")
            for row in table["rows"]:
                parts.append("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>")
            parts.append("</tbody></table>")
        for name in section.get("images", []):
            parts.append(f"<figure><img src='{html.escape(name, quote=True)}' alt='{html.escape(name)}'></figure>")
        for text in section.get("pre", []):
            parts.append(f"<pre>{html.escape(text)}</pre>")
        parts.append("</section>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_markdown(path, title, sections):
    parts = ["# " + title]
    for section in sections:
        parts += ["\n## " + section["title"], ""]
        parts += [str(text) + "\n" for text in section.get("paragraphs", [])]
        table = section.get("table")
        if table:
            clean = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
            parts.append("| " + " | ".join(map(clean, table["headers"])) + " |")
            parts.append("| " + " | ".join("---" for _ in table["headers"]) + " |")
            parts += ["| " + " | ".join(map(clean, row)) + " |" for row in table["rows"]]
        parts += [f"\n![{name}]({name})\n" for name in section.get("images", [])]
        parts += ["\n````json\n" + text + "\n````\n" for text in section.get("pre", [])]
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_pdf(path, title, sections):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, Preformatted

    font, bold = "Helvetica", "Helvetica-Bold"
    regular_path, bold_path = Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")
    if regular_path.exists() and bold_path.exists():
        if "PaperArial" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("PaperArial", str(regular_path)))
            pdfmetrics.registerFont(TTFont("PaperArial-Bold", str(bold_path)))
        font, bold = "PaperArial", "PaperArial-Bold"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PaperTitle", fontName=bold, fontSize=18, leading=23,
                              alignment=TA_CENTER, spaceAfter=18))
    styles.add(ParagraphStyle(name="PaperHeading", fontName=bold, fontSize=12, leading=16,
                              spaceBefore=15, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle(name="PaperBody", fontName=font, fontSize=9, leading=13,
                              spaceAfter=7))
    styles.add(ParagraphStyle(name="PaperCell", fontName=font, fontSize=7, leading=10))
    styles.add(ParagraphStyle(name="PaperCode", fontName="Courier", fontSize=6.5, leading=8))
    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=44, rightMargin=44,
                                 topMargin=42, bottomMargin=42, title=title)
    usable = A4[0] - 88
    story = [Paragraph(html.escape(title), styles["PaperTitle"])]
    for section in sections:
        story.append(Paragraph(html.escape(section["title"]), styles["PaperHeading"]))
        for paragraph in section.get("paragraphs", []):
            story.append(Paragraph(html.escape(str(paragraph)), styles["PaperBody"]))
        table = section.get("table")
        if table:
            rows = [[Paragraph(html.escape(str(cell)), styles["PaperCell"]) for cell in row]
                    for row in [table["headers"]] + table["rows"]]
            widths = ([usable * .31] + [usable * .69 / (len(table["headers"]) - 1)]
                      * (len(table["headers"]) - 1))
            figure = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            figure.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f8")),
                                        ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#bdc8d2")),
                                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                                        ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
            story += [figure, Spacer(1, 8)]
        for name in section.get("images", []):
            image_path = path.parent / name
            image = Image(str(image_path))
            max_height = 440 if name == "architectures.png" else 340
            scale = min(usable / image.imageWidth, max_height / image.imageHeight)
            image.drawWidth = image.imageWidth * scale
            image.drawHeight = image.imageHeight * scale
            story += [image, Spacer(1, 8)]
        for text in section.get("pre", []):
            # Courier has limited glyph coverage. Escapes preserve complete trace content.
            safe = text.encode("ascii", errors="backslashreplace").decode("ascii")
            lines = []
            for line in safe.splitlines():
                lines.extend(textwrap.wrap(line, width=108, replace_whitespace=False,
                                           drop_whitespace=False) or [""])
            story += [Preformatted("\n".join(lines), styles["PaperCode"]), Spacer(1, 8)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.drawString(44, 24, "Generated experiment paper - review before submission")
        canvas.drawRightString(A4[0] - 44, 24, str(doc.page))
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)


def generate_report(cfg, output_dir, scratch_results, llm_results, pipeline_result, data_info):
    """Generate HTML, Markdown, PDF, CSV, plots, and a paired-error JSON artifact."""
    directory = Path(output_dir) / "report"
    directory.mkdir(parents=True, exist_ok=True)
    scratch = _result_list(scratch_results)
    baselines = _result_list(llm_results)
    curves = _plot_results(directory, scratch)
    architecture = _plot_architecture(directory, cfg)
    title, sections, all_results, cases = _build_sections(
        cfg, scratch, baselines, pipeline_result, data_info,
        {"curves": curves, "architecture": architecture})
    _write_html(directory / "paper.html", title, sections)
    _write_markdown(directory / "paper.md", title, sections)
    _write_pdf(directory / "paper.pdf", title, sections)
    with (directory / "unified_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "count", "exact_match", "rouge_l",
                                                   "parameters", "mean_epoch_seconds", "best_val_loss"])
        writer.writeheader()
        for row in all_results:
            writer.writerow({"name": row.get("name", "agent_pipeline"),
                             **{key: row.get("metrics", {}).get(key, "")
                                for key in ("count", "exact_match", "rouge_l")},
                             **{key: row.get(key, "")
                                for key in ("parameters", "mean_epoch_seconds", "best_val_loss")}})
    (directory / "paired_errors.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    print(f"Generated paper and figures: {directory / 'paper.html'}", flush=True)
    return directory / "paper.html"
