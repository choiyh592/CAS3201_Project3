"""Few-shot tabular classification: LLM in-context prediction vs classical baselines.

Results are appended to a JSONL file one cell at a time, and finished cells are
skipped on restart, so the run can be interrupted and resumed safely.

  python run.py                 # full grid
  python run.py --quick         # small smoke test (also used for the demo)
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from data import DATASETS, Dataset

MODELS = ["meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
BASELINES = {
    "LogisticRegression": lambda: LogisticRegression(C=1.0, max_iter=2000),
    "XGBoost": lambda: XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, min_child_weight=0,
                                     n_jobs=4, verbosity=0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--shots", nargs="*", type=int, default=[0, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results/results.jsonl")
    ap.add_argument("--quick", action="store_true", help="1 dataset, 2 shot counts, 1 seed")
    args = ap.parse_args()
    if args.quick:
        args.datasets, args.shots, args.seeds = ["heart"], [0, 8], 1
        args.out = "results/quick.jsonl"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {tuple(json.loads(l)["key"]) for l in f if l.strip()}
    print(f"{len(done)} finished cells found in {args.out}", flush=True)
    data = {name: Dataset(name) for name in args.datasets}

    def record(key, auroc, **extra):
        rec = dict(key=list(key), method=key[0], dataset=key[1], cond=key[2], k=key[3], seed=key[4],
                   auroc=float(auroc), **extra)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done.add(key)
        print(f"{key[0]:34s} {key[1]:9s} {key[2]:9s} k={key[3]:<3d} seed={key[4]}  AUROC={auroc:.3f}  "
              + " ".join(f"{a}={b}" for a, b in extra.items()), flush=True)

    # ---- classical baselines (trained on the same k rows the LLM sees) ----
    for name, d in data.items():
        for k in [k for k in args.shots if k > 0]:
            for seed in range(args.seeds):
                Xtr, ytr, Xte, yte = d.encode(d.sample_shots(k, seed))
                for method, make in BASELINES.items():
                    key = (method, name, "-", k, seed)
                    if key not in done:
                        clf = make().fit(Xtr, ytr)
                        record(key, roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))

    # ---- LLMs ----
    import torch
    from llm import LLMScorer
    for model_id in args.models:
        cells = [(model_id, name, cond, k, seed)
                 for name in data for cond in ("semantic", "anonymised") for k in args.shots
                 # zero-shot has no sampled rows (one seed) and is pure chance when anonymised
                 for seed in range(args.seeds if k > 0 else 1) if not (cond == "anonymised" and k == 0)]
        todo = [c for c in cells if c not in done]
        if not todo:
            continue
        llm = LLMScorer(model_id)
        print(f"Loaded {model_id}: {llm.n_params / 1e9:.2f}B parameters, dtype={llm.dtype}, "
              f"{len(todo)} cells to run", flush=True)
        for key in todo:
            _, name, cond, k, seed = key
            d, anon = data[name], cond == "anonymised"
            prefix, suffixes = d.prompt_parts(d.sample_shots(k, seed), anon)
            neg, pos = d.labels(anon)
            t0 = time.time()
            while True:
                try:
                    scores, n_prefix = llm.score(prefix, suffixes, neg, pos)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if llm.token_budget < 2000:
                        raise
                    llm.token_budget //= 2
                    print(f"OOM - token budget lowered to {llm.token_budget}", flush=True)
            record(key, roc_auc_score(d.y[d.test_idx], scores), prefix_tokens=n_prefix,
                   secs=round(time.time() - t0, 1))
        llm.unload()
        del llm
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
