"""Short diagnosis of the odd cells (below-chance zero-shot, Qwen degrading with shots).
1. Is the prefix cache exact for this model?  2. What drives the zero-shot score?
3. Does answering A/B instead of No/Yes (same real column names) change the result?"""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from data import Dataset
from llm import LLMScorer

out = open("results/diagnosis.jsonl", "a")
def log(**kw):
    print(json.dumps(kw), flush=True); out.write(json.dumps(kw) + "\n"); out.flush()

for model_id in sys.argv[1:]:
    m = LLMScorer(model_id)
    for name in ("churn", "credit"):
        d = Dataset(name); y = d.y[d.test_idx]; sel = list(range(0, len(y), 4))
        # 1. cache exactness
        prefix, suf = d.prompt_parts(d.sample_shots(8, 0), False)
        a, _ = m.score(prefix, [suf[i] for i in sel], "No", "Yes")
        b, _ = m.score(prefix, [suf[i] for i in sel], "No", "Yes", use_cache=False)
        log(model=model_id, dataset=name, test="cache_vs_nocache", max_abs_diff=float(np.abs(a - b).max()),
            score_std=float(b.std()), auroc_cache=roc_auc_score(y[sel], a), auroc_nocache=roc_auc_score(y[sel], b))
        # 2. zero-shot: which features does the score follow, and how does the label follow them?
        prefix, suf = d.prompt_parts([], False)
        z, _ = m.score(prefix, suf, "No", "Yes")
        X = d.X.iloc[d.test_idx]
        cors = {}
        for c in X.columns:
            if c in d.cat_cols:
                for v in X[c].astype(str).unique():
                    f = (X[c].astype(str) == v).to_numpy(float)
                    if 10 < f.sum() < len(f) - 10:
                        cors[f"{c}={v}"] = (float(np.corrcoef(f, z)[0, 1]), float(np.corrcoef(f, y)[0, 1]))
            else:
                f = X[c].fillna(X[c].median()).to_numpy(float)
                cors[c] = (float(np.corrcoef(f, z)[0, 1]), float(np.corrcoef(f, y)[0, 1]))
        top = sorted(cors.items(), key=lambda kv: -abs(kv[1][0]))[:6]
        log(model=model_id, dataset=name, test="zero_shot_drivers", auroc=roc_auc_score(y, z),
            frac_pred_yes=float((z > 0).mean()),
            top_features=[dict(feature=k, corr_with_score=round(v[0], 2), corr_with_label=round(v[1], 2)) for k, v in top])
        # 3. label words: No/Yes vs A/B, real column names
        for k in (0, 8, 32):
            for letters in (False, True):
                au = []
                for seed in range(5 if k else 1):
                    prefix, suf = d.prompt_parts(d.sample_shots(k, seed), False, letter_labels=letters)
                    neg, pos = ("A", "B") if letters else ("No", "Yes")
                    au.append(roc_auc_score(y, m.score(prefix, suf, neg, pos)[0]))
                log(model=model_id, dataset=name, test="label_words", k=k, labels="A/B" if letters else "No/Yes",
                    auroc_mean=round(float(np.mean(au)), 3), auroc_per_seed=[round(float(x), 3) for x in au])
    m.unload(); del m
