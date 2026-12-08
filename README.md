# 🧮 Fine-Tuning Llama 3.1 8B with QLoRA for Text-to-SQL

Teaching an open 8B language model to turn plain-English questions into **correct SQL**, and proving it with an **automatic, execution-based evaluation harness**.

> **Result:** QLoRA fine-tuning raised **execution accuracy from 67.89% to 73.89%** (+6.0 points) on the identical, fully held-out **1,034-question Spider test set**, with the largest gains on the hardest SQL: **+12.5 points on set operations** and **+12.0 points on nested subqueries**. The training run cost about **$1.40** on a single A10G GPU.

---

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Codebase](#codebase)
- [Getting Started](#getting-started)
- [Design Decisions](#design-decisions)
- [Engineering Challenges](#engineering-challenges)
- [Limitations & Future Work](#limitations--future-work)
- [Author](#author)

---

## Overview

Text-to-SQL lets non-technical users query a database by asking a question such as *"How many singers are older than 30?"*. The model has to understand the question, read the database schema, choose the right tables and columns, and write valid SQL.

Open models are capable but unreliable here, especially for **multi-table joins, nested subqueries and set operations**. Many projects also measure success loosely, by checking whether the SQL *looks* right or by asking another LLM to grade it. Neither tells you whether the query actually returns the right data.

This project:

1. **Builds the measurement first:** an evaluation harness that executes every generated query against the real SQLite database and compares results with the reference answer.
2. **Measures baselines** (zero-shot and few-shot) with that harness.
3. **Fine-tunes Llama 3.1 8B Instruct with QLoRA** on the Spider benchmark using a single 24 GB GPU.
4. **Reports the improvement** on a test set that was used exactly once.

---

## Results

### Headline (full test set, n = 1,034)

| Model | Execution accuracy | Exact match |
|---|---:|---:|
| Llama 3.1 8B Instruct, zero-shot (baseline) | **67.89%** | 32.5% |
| **+ QLoRA fine-tuning** (rank 16, 2 epochs) | **73.89%** | not measured |
| **Improvement** | **+6.0 pts** | |

### Execution accuracy by SQL feature (full test set)

| Feature | Zero-shot | Fine-tuned | Change |
|---|---:|---:|---:|
| Aggregation (`GROUP BY`, `COUNT`, `AVG`, …) | 69.4% | 74.8% | **+5.4** |
| Join | 59.1% | 62.3% | **+3.2** |
| Subquery (nested `SELECT`) | 43.4% | 55.4% | **+12.0** |
| Set operation (`UNION`, `INTERSECT`, `EXCEPT`) | 43.8% | 56.3% | **+12.5** |

*A question can belong to more than one feature group.*

Fine-tuning helped in every category, and **most on the hardest ones**. This suggests the model learned SQL structure, not just formatting.

### Prompting vs fine-tuning (200-question sample)

| Approach | Execution accuracy | Exact match |
|---|---:|---:|
| Zero-shot | 60.5% | 29.0% |
| Few-shot (2 examples) | 60.0% | 34.5% |
| QLoRA fine-tuned | **68.0%** | not measured |

Few-shot prompting made the SQL look more like the reference (exact match +5.5) without making it more **correct** (execution accuracy flat). Fine-tuning improved correctness.

### Error analysis (fine-tuned model)

270 of 1,034 questions (26.1%) were still answered incorrectly:

| Failure type | Share of failures |
|---|---:|
| Query ran but returned the wrong result | 83% |
| Syntax or execution error | 16% |
| Error in the reference SQL | ~1% |

Most remaining errors involve **joins and aggregations**, the natural targets for the next iteration.

> Every number above comes from the same automatic harness, the same held-out test set and the same greedy decoding settings, and is recorded in the experiment ledger (`runs/`) and MLflow.

---

## System Architecture

```mermaid
flowchart LR
    A[(Spider dataset<br/>questions + SQL)] --> B[Data prep<br/>chat template + schema + PK/FK]
    B --> C[JSONL splits<br/>train 6,300 · val 700 · test 1,034]
    C --> D[Baselines<br/>zero-shot + few-shot · vLLM]
    C --> E[QLoRA training<br/>4-bit NF4 · rank 16 · completion-only]
    E --> F[Checkpoints<br/>every 500 steps]
    D --> G{Evaluation harness<br/>execute SQL on SQLite<br/>compare result sets}
    F --> G
    G --> H[Checkpoint selection<br/>by validation accuracy]
    G --> I[Results<br/>ledger · MLflow · error analysis]
```

---

## How It Works

### 1. Data preparation

- Uses the **Spider** benchmark: around 10,000 question/SQL pairs across 166+ databases.
- Each example is formatted with the Llama chat template:
  - **system:** task instructions + the database schema (tables, columns, types) + **primary and foreign keys**
  - **user:** the natural-language question
  - **assistant:** the reference SQL
- Splits: **6,300 train / 700 validation / 1,034 test**. Spider's official development set is the **test set** and is used only for final reporting.
- Optional token-overlap **schema linking** (`--schema-linking`) trims the schema to tables and columns mentioned in the question.

### 2. Execution-based evaluation harness

For every question, `eval/run_eval.py`:

1. runs the model's SQL **and** the reference SQL against the real SQLite database,
2. compares the two result sets, ignoring row order, to compute **execution accuracy**,
3. computes a stricter **exact-match** score on normalised SQL, and
4. stratifies results by SQL feature: aggregation, join, subquery and set operation.

Running the harness in **gold mode** (the reference SQL in place of model output) returns 100%, which confirms the harness itself works before any model is scored.

### 3. Baselines

The untouched **Llama 3.1 8B Instruct** model is evaluated zero-shot and few-shot with **vLLM** (greedy decoding, temperature 0, up to 300 new tokens). These numbers are the bar fine-tuning has to beat.

### 4. QLoRA fine-tuning

- The base model is loaded in **4-bit NF4** with double quantisation (bitsandbytes).
- **LoRA adapters** (rank 16, alpha 32) are trained on the attention projections `q_proj`, `k_proj`, `v_proj` and `o_proj`, about **0.17% of the parameters**.
- **Completion-only supervision:** a custom data collator masks the prompt and schema so the loss covers only the SQL answer.
- 2 epochs (1,576 steps), effective batch size 8, learning rate 2e-4 with a cosine schedule, gradient checkpointing, max length 2,048 tokens.
- Checkpoints are saved every 500 steps for validation-based selection.

### 5. Serverless GPU execution

Baselines, training and evaluation run as **Modal** functions on an **A10G (24 GB)** GPU. Code and data are baked into the container image, so every run uses exactly the committed code. Checkpoints and results are written to a persistent Modal volume.

### 6. Tracking and analysis

- `runs/` is a git-tracked **experiment ledger**: Markdown plus a JSON record for every baseline, training run and evaluation.
- **MLflow** logs parameters and metrics for each run.
- `analysis/error_analysis.py` buckets failures and writes a sample of failing examples to `analysis/failures.md` for manual review.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Base model | Meta Llama 3.1 8B Instruct |
| Fine-tuning | PEFT (LoRA), bitsandbytes (4-bit NF4), Hugging Face Transformers, Accelerate |
| Inference | vLLM (batched, greedy) |
| Data | Spider benchmark, Hugging Face Datasets, JSONL |
| Evaluation | SQLite execution accuracy, exact match, feature stratification |
| Compute | Modal serverless GPUs (A10G 24 GB) |
| Tracking | MLflow + git-tracked run ledger |
| Tooling | Python 3.12, uv |

---

## Codebase

```text
.
├── modal_app.py              # Modal entry points: run_baseline, run_train, eval_checkpoint
├── data_prep/
│   ├── SCOPE.md              # Project scope and data-staging contract
│   ├── stage_spider.py       # Builds train/val/test JSONL (schema + PK/FK), fetches SQLite DBs
│   └── loader.py             # Dataset loading helpers
├── eval/
│   └── run_eval.py           # Execution-accuracy + exact-match harness, feature stratification
├── training/
│   ├── run_baseline.py       # Zero-shot / few-shot baselines (vLLM)
│   └── train_qlora.py        # QLoRA training, completion-only collator, checkpoint evaluation
├── analysis/
│   ├── error_analysis.py     # Failure bucketing + example dump
│   └── failures.md           # Sample of failing predictions for manual review
├── runs/
│   ├── RUNS.md               # Experiment ledger (every run, every number)
│   ├── *.json                # Per-run result records
│   └── backfill_mlflow.py    # Loads ledger records into MLflow
├── docs/
│   ├── decisions.md          # Design decisions (context → options → decision → why)
│   ├── PROBLEMS.md           # Issues hit during the build: symptom → root cause → fix
│   ├── RESULTS.md            # Full results and caveats
│   ├── RUNBOOK.md            # Commands from checkout to results
│   └── development-log.md    # Chronological build log
├── scripts/
│   └── push_repo.sh          # Sync helper for a Modal volume
├── pyproject.toml / uv.lock  # Dependencies
└── README.md
```

| File | What to look at |
|---|---|
| `eval/run_eval.py` | How generated and reference SQL are executed and compared |
| `training/train_qlora.py` | 4-bit loading, LoRA config and the custom completion-only collator |
| `data_prep/stage_spider.py` | Prompt format with schema and primary/foreign keys; split discipline |
| `modal_app.py` | Image-baked code, GPU functions and result persistence |
| `runs/RUNS.md` | The full experiment ledger behind every reported number |

---

## Getting Started

### Prerequisites

- Python **3.12+** and [uv](https://docs.astral.sh/uv/)
- A [Modal](https://modal.com/) account (for GPU runs)
- A [Hugging Face](https://huggingface.co/) token with access to `meta-llama/Llama-3.1-8B-Instruct`

### 1. Install and authenticate

```bash
uv sync
modal token new
modal secret create huggingface-secret HF_TOKEN="hf_..."
```

### 2. Prepare the data

```bash
uv run python data_prep/stage_spider.py --out data/processed --fetch-databases
# -> data/processed/{train,val,test}.jsonl  (6,300 / 700 / 1,034)
# -> Spider SQLite databases under data/spider/
```

### 3. Validate the harness (no GPU needed)

```bash
uv run python eval/run_eval.py \
    --test-jsonl data/processed/test.jsonl \
    --db-dir data/spider/spider_data/database \
    --gold-mode --max-examples 60
# expected: 100% (confirms the harness works)
```

### 4. Run the baselines

```bash
# zero-shot, full test set  -> 67.89%
modal run modal_app.py::run_baseline --model meta-llama/Llama-3.1-8B-Instruct

# few-shot (2 examples) on a 200-question sample
modal run modal_app.py::run_baseline --model meta-llama/Llama-3.1-8B-Instruct \
    --few-shot 2 --max-examples 200
```

### 5. Fine-tune with QLoRA

```bash
modal run modal_app.py::run_train \
    --model meta-llama/Llama-3.1-8B-Instruct --epochs 2 --rank 16
# checkpoints are saved to the 'llama33-runs' Modal volume
```

### 6. Evaluate the fine-tuned model

```bash
modal run modal_app.py::eval_checkpoint \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --checkpoint-dir /runs/checkpoints/run1/checkpoint-1576 \
    --max-rows 1034 --split test
# -> 73.89%
```

### 7. Explore the experiments

```bash
modal volume get llama33-runs mlflow.db ./mlruns/mlflow.db
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Credentials are never stored in the repository; the Hugging Face token lives in a Modal secret.

---

## Design Decisions

| Decision | Why |
|---|---|
| **Execution accuracy, not LLM-as-judge** | Benchmark standard, fully reproducible, no judge bias, and two different but correct queries both get credit. |
| **Test set used exactly once** | The only defensible way to report accuracy; keeping Spider's dev split as test keeps numbers comparable to published results. |
| **QLoRA on an 8B model** | Full fine-tuning would need about 60 GB of GPU memory; QLoRA fits a 24 GB GPU, and the same code scales to 70B with a GPU change. |
| **Completion-only supervision** | The model learns to write SQL rather than to reproduce prompts and schemas. |
| **Baselines before training** | Without a fair baseline, "fine-tuning helped" means nothing. |
| **Serverless GPUs (Modal)** | Code-as-deployment, automatic shutdown (no idle cost), and the same code runs on larger GPUs. |
| **One clean, fully evaluated result** | A single well-measured improvement is more convincing than several unanalysed variants. |

Full context for each decision is in [`docs/decisions.md`](docs/decisions.md).

---

## Engineering Challenges

| Problem | Root cause | Fix |
|---|---|---|
| Cloud SDK calls from tutorials failed | Installed SDK version had removed those APIs | Read the installed package source; switched to supported volume, CLI and image APIs |
| vLLM ran out of GPU memory | Default 131k-token context needs ~16 GB of KV cache on a 24 GB GPU | Capped `max_model_len` at 8,192 tokens |
| GPU sampler crashed at start-up | JIT-compiled sampler needs a CUDA toolkit missing from the image | Disabled that sampler via an environment flag |
| Completion-only collator missing | Removed from the latest version of the training library | Wrote a ~20-line custom collator |
| Training stopped after one step | `max_steps` semantics changed in the trainer | Set `max_steps=-1` so epochs control training |
| Containers ran an old copy of the code | Shared-volume snapshot served stale files | Baked code into the image; kept only outputs on the volume |

Every issue is documented with symptom, root cause, fix and evidence in [`docs/PROBLEMS.md`](docs/PROBLEMS.md).

---

## Limitations & Future Work

**Limitations**

- One training run and one seed; the reported model is the **final** checkpoint (validation-based selection across checkpoints is implemented but was not re-run).
- Results are stratified by SQL feature; stratification by Spider's official difficulty levels is not yet included.
- Exact match was not recorded for the fine-tuned model.

**Next steps**

- Re-run checkpoint selection by validation execution accuracy across all saved checkpoints.
- Add difficulty-level reporting (easy / medium / hard / extra-hard).
- Improve join handling with stronger schema linking and more diverse training data.
- Run a rank-32 ablation and scale the same pipeline to a 70B model on a larger GPU.

---

## Author

**Md. Shahanur Zilane**, Machine Learning & AI Engineer

- GitHub: [ZilanAlvi](https://github.com/ZilanAlvi)
- LinkedIn: [zilane](https://www.linkedin.com/in/zilane)

If you find this project useful, consider giving it a ⭐.
