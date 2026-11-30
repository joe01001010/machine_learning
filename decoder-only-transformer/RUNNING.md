# Run the complete assignment

`main.py` is the single entry point. The files in `assignment/` are the readable
components it connects; the `step_*.py` files remain as learning examples.

## PyCharm

1. Open `main.py` in this folder.
2. Use the existing project interpreter: `machine_learning/.venv/Scripts/python.exe`.
3. Right-click in the editor and select **Run 'main'**.

Running with no parameters uses `experiment_config.json` and performs the full
experiment. It selects the RTX 5080 automatically. The full experiment trains
six scratch configurations, evaluates the same complete filtered test split
with the scratch models and two Qwen prompting settings, and runs the three-agent
pipeline on the frozen 100-question subset. This is a long experiment.

For a small integration run, set the run configuration's **Parameters** field
to `--smoke`. That trains two small-data configurations for one epoch and checks
the LLM and pipeline on five common test examples. Smoke outputs are labelled
and must not be presented as the full assignment results.

The equivalent commands from a terminal using the configured environment are:

```powershell
python main.py --smoke
python main.py
```

## What the program does

1. Loads the official SciQ train/validation/test files and removes empty support.
2. Builds the vocabulary using training data only, includes the question/context
   in every scratch example, and supervises answer tokens and EOS only.
3. Freezes 100 test questions in `data/frozen_test_100_seed42.json`.
4. Trains depths 2, 4, and 6 with embedding width 256 and eight attention heads.
5. Saves the best checkpoint by validation loss, epoch losses/times, parameter
   counts, generated answers, Exact Match, and ROUGE-L for each configuration.
6. Evaluates `Qwen/Qwen3-1.7B` with zero-shot and three-shot support-grounded
   prompts. The three demonstrations come exclusively from the training split.
7. Runs three actual local LLM calls per frozen question: candidate/evidence,
   four-criterion linguistic audit, and final adjudication. It saves all prompts,
   responses, quote checks, structured decisions, usage, and five trace examples.
8. Produces a unified results table, learning/parameter figures, architectural
   diagrams, paired error analysis, and an editable paper plus PDF.

## Architecture interpretation

The handout's title says decoder-only while its detailed requirements include
encoder-decoder cross-attention and 2/2, 4/4, 6/6 encoder/decoder stacks.
The default explicitly implements **both** interpretations:

| Setting | Depth means | Source conditioning |
| --- | --- | --- |
| `decoder_only` | N causal blocks | Question/context prefix plus answer-only loss |
| `encoder_decoder` | N encoder + N decoder blocks | Encoder memory and decoder cross-attention |

All attention calculations are implemented from projections, matrix
multiplication, masks, and softmax. The code does not use `nn.Transformer` or
`nn.MultiheadAttention`. Both families use the same data, tokenizer, dimensions,
metrics, and token budgets. Their tokenization/truncation settings are recorded.
If the instructor specifies one interpretation, change `architectures` in the
configuration. The default extra comparison covers the conflicting wording.
“All four models” is likewise documented as ambiguous rather than silently
changing the three listed depths.

## Outputs and resuming

Outputs are placed in `runs/full_<configuration fingerprint>/` or the corresponding
`smoke_...` folder. The console prints its exact path. The final report includes:

- `report/paper.pdf`, an automatically generated experiment paper with trace appendices.
- `report/paper.html` and `report/paper.md`, readable/editable versions.
- `report/unified_results.csv`, figures, architecture diagrams, and paired error examples.
- `results.json`, `manifest.json`, data/vocabulary/configuration metadata.
- `scratch/<configuration>/best.pt`, `latest.pt`, epoch history, and predictions.
- LLM and pipeline results with per-question caches and complete traces.

The program resumes matching scratch checkpoints and LLM call caches. It
compares settings, data, model revision, and implementation fingerprints before
reuse. A changed experiment should use a new `--output` directory if old
checkpoints no longer match. Interrupting with the IDE Stop button can lose the
current epoch; completed epochs and calls remain available.

To run one stage using the same entry point:

```powershell
python main.py --stage scratch
python main.py --stage llm
python main.py --stage agents
python main.py --stage report
```

Partial reports identify missing stages. Use the full run before submitting
results. The paper is generated from measured outputs; read and edit its analysis
and add any course-required author details before submission. Structured auditor
flags are model judgments, and exact-quote checks do not prove entailment or
guarantee removal of hallucinations.

## Dependencies on another machine

First install the CUDA build, then the experiment libraries from PyPI:

```powershell
python -m pip install -r requirements.txt
python -m pip install --index-url https://pypi.org/simple -r requirements-experiments.txt
```

The current PyCharm environment is already configured. The Qwen weights are
cached under `data/huggingface/`; no paid API or API key is used.

Run focused checks with:

```powershell
python -m unittest discover -s tests -v
```
