# Few-shot tabular prediction with LLMs

Can an LLM's prior knowledge stand in for training data? This project compares LLM
in-context prediction with classical models on tabular binary classification when
only 0–64 labelled rows are available.

- **LLMs (inference only):** `meta-llama/Llama-3.2-3B-Instruct` (3.21B parameters),
  `Qwen/Qwen2.5-7B-Instruct` (7.62B parameters)
- **Baselines:** logistic regression, XGBoost, trained on the same k rows
- **Datasets (OpenML):** adult, diabetes, credit-g, heart-statlog, telco-customer-churn
- **Ablation:** the same prompts with column names, category values and labels anonymised

The codebase was written from scratch for this project on top of Hugging Face
Transformers, scikit-learn and XGBoost. No existing project code was reused.

## Files

| File | Purpose |
|---|---|
| `data.py` | Dataset loading, class-balanced k-shot sampling, row-to-text prompts, baseline encoding |
| `llm.py` | LLM scoring (`logit(Yes) − logit(No)`) with a shared prefix KV cache |
| `run.py` | Full experiment grid; appends to `results/results.jsonl` and resumes after interruption |
| `plot.py` | Builds `results/curves.png`, `results/average.png`, `results/summary.md` |
| `diagnose.py` | Follow-up checks on surprising cells; writes `results/diagnosis.jsonl` |
| `demo.ipynb` | Short end-to-end demonstration |
| `launch.sh` | Starts `run.py` detached from the terminal |

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login        # Llama-3.2 is gated: accept the licence on its model page first
```

Hardware used: one RTX 3090 (24 GB). Llama runs in float32, Qwen in float16.
The dataset files are in `data_cache/` (downloaded from OpenML).

## Run

```bash
python run.py --quick        # 1 dataset, 2 shot counts, 1 seed: about a minute per model
python run.py                # full grid: 760 cells
python plot.py               # charts and tables from results/results.jsonl
jupyter lab demo.ipynb       # demonstration notebook
```

## Protocol

For each dataset a fixed test set of 200 rows is held out (135 for heart). For each
k in {0, 4, 8, 16, 32, 64} and each of 5 seeds, k class-balanced rows are drawn from
the remaining rows. The LLM sees them as worked examples in the prompt; the baselines
are trained on them. The metric is test AUROC.

## Results

Mean test AUROC over the five datasets (5 seeds each):

| Method | k=0 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct | 0.666 | 0.706 | 0.717 | 0.711 | 0.696 | 0.702 |
| Qwen2.5-7B-Instruct | 0.703 | 0.710 | 0.721 | 0.720 | 0.717 | 0.699 |
| Llama, anonymised columns | – | 0.570 | 0.594 | 0.599 | 0.587 | 0.584 |
| Qwen, anonymised columns | – | 0.660 | 0.653 | 0.685 | 0.698 | 0.696 |
| Logistic regression | – | 0.653 | 0.695 | 0.755 | 0.778 | 0.799 |
| XGBoost | – | 0.541 | 0.621 | 0.710 | 0.743 | 0.769 |

- The LLMs lead with 0–8 labelled rows; logistic regression is better from 16 rows on.
- The LLM curves are nearly flat in k, and anonymising the columns removes most of
  their advantage, so their performance is mostly prior knowledge.
- On credit and churn some zero-shot cells are below chance. `diagnose.py` shows the
  models' priors point the wrong way for those datasets (for example, both models read
  "critical credit history" as bad risk, while in credit-g it goes with good credit).
  Qwen also gets worse on churn when examples are added; the cause was not identified.

See `results/summary.md` for all tables and `results/curves.png` for the per-dataset curves.
