# Rethinking Correctness for Uncertainty Estimation in Clinical Prediction with Vision–Language Models

A code package for anonymous review, covering text/image inference, four uncertainty estimation (UE) baselines, two axes for evaluating correctness criteria, and a local annotation interface. 

## Contents

```text
.
├── infer.py                     # vLLM text/image inference and raw top-k logits
├── score.py                     # Four answer-only UE scores and alignment diagnostics
├── axes.py                      # Group-level and equally weighted group axis estimates
├── annotate.py                  # Annotation server using the Python standard library
├── core/                        # Answer parsing, baselines, statistics and Parquet I/O
├── static/                      # Annotation HTML, CSS and JavaScript
├── examples/                    # Synthetic axis input
├── environment.yml
└── requirements.txt             # Single dependency list for all entry points
```

Keep models, review inputs and generated outputs outside this release directory.

## Installation

Use Python 3.12, preferably through Conda:

```bash
conda env create -f environment.yml
conda activate clinical-correct
python axes.py --input examples/axes_input.csv --output outputs/axes_demo.csv
```

Alternatively, install into an existing compatible environment with `python -m pip install -r requirements.txt`. The single requirements file includes inference and scoring dependencies; installing it also installs vLLM and its GPU stack. The annotation server itself uses only the standard library.

The numerical/scoring versions retain the previous constraints. vLLM is unpinned and must resolve against the shared PyTorch and Transformers versions. This is an installation manifest, not a portable lock file. The inference code requires `StructuredOutputsParams` and `logprobs_mode="raw_logits"`; the development environment used a development build of vLLM. A fresh unified installation and actual GPU generation require separate validation on the target hardware.

## 1. Text and image inference

Text input is `DATASET_DIR/test.parquet`, with one task per row:

| Column | Content |
|---|---|
| `task_id` | Task identifier |
| `question` | Question and candidate-answer instructions |
| `data` | Clinical context as text or a preprocessed event structure |
| `label` | List of reference labels |

```bash
# Run long inference jobs in tmux. Set MODEL and DATASET_DIR to local resources.
tmux new -s clinical-inference
python infer.py \
  --dataset_dir "$DATASET_DIR" --dataset_name clinical_qa \
  --model_path "$MODEL" --output_dir outputs/clinical-inference \
  --splits test --split_alias test=test \
  --n_responses 10 --topn 20 --temperature 1.0 \
  --qa_json_output --qa_json_strategy prompt \
  --tensor_parallel_size 1 --seed 0
# Detach with Ctrl-b d; reconnect with tmux attach -t clinical-inference.
```

`--qa_json_output` requests JSON with string-valued `answer` and `reasoning` fields and caps generation at 2,048 tokens. `--qa_json_strategy prompt` constrains only the prompt, so malformed outputs remain possible. The default `auto` uses structured decoding. Changing this option changes the generation protocol; this example illustrates the interface rather than an exact configuration for every reported experiment.

For image input, add `--multimodal --image_root "$IMAGE_ROOT"`. Input then uses `DATASET_DIR/test/*.parquet` and requires `question`, `prompt`, `label` and `image_paths`. The last column contains a list of image paths, and `<image>` markers in the prompt should correspond to the images. The model must support images. Existing image selection, missing-image checks and context truncation are retained.

Outputs are written under `outputs/clinical-inference/clinical_qa/`. Result and logit shards share row order and use these prefixes:

```text
clinical_qa_32k_MODEL-TAG_raw_nres-10_set-test
clinical_qa_32k_MODEL-TAG_raw_nres-10_logits_set-test
```

Results contain `answer_0` … `answer_9`; logits contain `gen_topk_logits_0` … `gen_topk_logits_9`, with each token represented as `[{"token_id": ..., "logit": ...}, ...]`. Scoring requires paired files from the same inference run and the original generation model's tokenizer.

Result Parquet files also store prompts and reference labels. These generated files may therefore contain source clinical information even though terminal logging mainly reports counts and paths.

## 2. Four uncertainty baselines

```bash
# RESULTS and LOGITS may be exact Parquet paths or complete, unsuffixed shard prefixes.
python score.py \
  --results "$RESULTS" --logits "$LOGITS" \
  --tokenizer "$MODEL" --n-responses 10 \
  --nli-model microsoft/deberta-large-mnli \
  --output outputs/ue.csv
```

Semantic Entropy requires NLI weights. For offline use, point `--nli-model` to a complete local model directory. Run large scoring jobs in tmux.

| Baseline | Input | Score |
|---|---|---|
| Self-Certainty | Response 0 `answer` tokens | Negative mean token confidence from the renormalised top-K distribution |
| LogTokU | The same answer-token logits | Original Dirichlet AU × EU formula, averaged over the five highest token uncertainties |
| Answer Entropy | Parseable `answer` strings across responses | Empirical Shannon entropy after clinical text normalisation |
| Semantic Entropy | Parseable `answer` strings across responses | Bidirectional NLI entailment, greedy clustering in first-occurrence order, and entropy from answer frequencies |

Higher values always indicate greater uncertainty. Self-Certainty uses a truncated top-K approximation rather than the full vocabulary. Entropies use natural logarithms and retain the original numerical stabilisation terms.

All methods use the same eligibility rule: response 0 must yield a non-empty string `answer`. Parsing first tries the complete JSON, then recovers the last decodable object containing a string `answer`. Unparseable response-0 samples are excluded rather than labelled incorrect. Unparseable repeated answers are omitted from the entropy estimates. Token methods align only the answer content, excluding reasoning.

The outputs are `ue.csv`, `ue.alignment.csv` and `ue.json`: per-sample scores, alignment shifts/hit rates, and eligibility counts. If `example_id` is absent, row IDs are assigned across the complete concatenated result table before filtering. Do not score shards separately and treat their row indices as global IDs. Without paired IDs, the loader can check only row counts; users must ensure matching row order.

## 3. Two correctness-criterion axes

The object being evaluated is an automatic correctness criterion. Input must contain the same parseable samples with final binary human judgements, using a common retained mask for all UE methods.

For each dataset–model group and criterion:

- **Axis 1 — Human Validation Consistency:** `(weighted sensitivity + weighted specificity) / 2`, treating human-correct samples as positive.
- **Axis 2 — UE Performance Fidelity:** `1 − mean_m |AUROC(U_m, incorrect_c) − AUROC(U_m, incorrect_human)|`, treating incorrect samples as positive, using the same design weights and giving ties half credit.

Within each group, use `weight`; the four UE methods receive equal weight. The final `macro_equal_group` row averages group scores equally. Do not pool samples or average AUROCs before taking absolute differences. For dataset-level results, run the same entry point on that dataset's model groups.

| CSV column | Contract |
|---|---|
| `group`, `example_id` | Jointly unique key linking UE, human annotations and automatic judgements |
| `weight` | Strictly positive design weight; use 1 for a simple random sample |
| `human_correct` | `0/1` or `false/true`; ambiguous judgements must be resolved separately |
| `correct_<name>` | Binary column for each automatic criterion; at least one is required |
| `ue_self_certainty`, `ue_logtoku`, `ue_answer_entropy`, `ue_semantic_entropy` | Four finite uncertainty scores |

```bash
python axes.py --input "$ALIGNED_AUDIT_CSV" --output outputs/axes.csv
```

Users supply automatic criterion labels from their own evaluators; this package does not run the complete BEM or judge experiments. Join inputs on `group + example_id`, not on row indices after filtering. For stratified human review, weights should come from the fixed sampling plan rather than assuming that all annotations form a uniform population sample.

This entry point exports point estimates and per-method AUROCs. It does not implement the full study bootstrap, confidence intervals, criterion selection or clinical-error stratification. Single-class labels make AUROC undefined and cause an explicit error; the axis calculation does not substitute 0.5.

## 4. Annotation interface

Place review inputs at `PROJECT_ROOT/audit/GROUP/reviewer_1_blinded.csv`, then start the local server:

```bash
python annotate.py --project-root "$PROJECT_ROOT" --db outputs/annotation/clinical-review.sqlite3
```

Open `http://127.0.0.1:8765` and use an anonymous reviewer ID such as `reviewer_1`.

Input fields include `audit_id`, `task_question`, `candidate_label_space`, `gold_labels`, `gold_canonical_names`, `answer_text`, `reasoning_text` and `raw_model_output`. Additional source columns, such as `example_id` and sampling weights, are preserved on export.

The interface shows answers, reasoning and raw outputs, and supports correct/incorrect/ambiguous judgements, error categories, notes, autosave and CSV export. Keep automatic correctness judgements out of reviewer input CSVs to maintain blinding. The interface displays textual evidence; it is not an image viewer.

An incorrect judgement requires an error category. Shortcuts: `1–3` select the judgement, `J/K` navigate, and `Ctrl/Command + Enter` saves and advances. Once review is finalised, map exported `overall_correct_incorrect_ambiguous` values to the axis input's `human_correct`; do not automatically map ambiguous to incorrect.

The server is intended for local use. Reviewer IDs select annotation sessions and are not authentication credentials. Exports preserve source fields, and SQLite stores reviewer IDs, notes and timestamps.

## Runtime checks

With dependencies installed, check the entry points and synthetic axis input:

```bash
python score.py --help
python axes.py --input examples/axes_input.csv --output outputs/axes.csv
python annotate.py --help
python infer.py --help
```

The example CSV is synthetic. These commands check imports, argument parsing and an axis calculation; they do not validate GPU generation or real NLI model scoring.

The baseline functions return lists of per-sample uncertainty values. They do not accept correctness callbacks or return detection summaries. `core/metrics.py` provides only `auroc(y_true, y_score)`, with 1 denoting the positive class; use incorrect labels as positive when evaluating uncertainty. Study-specific weighted statistics and answer entropy remain in `core/study_metrics.py`.
