"""Datasets, few-shot splits and row-to-text serialisation.

Each dataset is a binary classification table with human-readable column names.
Two serialisations are produced for every row:
  * semantic   - real column names, real category values, a real question
  * anonymised - columns become f1..fn, categories become c1..cm, labels A/B
The anonymised view keeps all statistical information but removes everything
the LLM's prior knowledge could latch on to.
"""
import os
import re

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
N_TEST = 200
TEST_SEED = 1234


def read_arff(path):
    """Minimal ARFF reader (scipy's cannot handle string attributes / '?')."""
    names, start = [], 0
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        low = line.strip().lower()
        if low.startswith("@attribute"):
            m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)", line.strip(), re.I)
            names.append(m.group(1).strip("'\""))
        elif low.startswith("@data"):
            start = i + 1
            break
    from io import StringIO
    body = "\n".join(l for l in lines[start:] if l.strip() and not l.startswith("%"))
    return pd.read_csv(StringIO(body), names=names, quotechar="'", skipinitialspace=True,
                       na_values=["?", "", " "])


def _codes(mapping):
    return lambda s: s.map(lambda v: mapping.get(int(v), str(v)) if pd.notna(v) else v)


def _yn(s):
    return s.map({0: "no", 1: "yes"})


# name -> spec. `rename` gives readable column names, `recode` turns integer
# codes into words, `drop` removes ids / redundant columns.
SPECS = {
    "adult": dict(
        file="adult.arff", target="class", positive=">50K",
        drop=["fnlwgt", "education-num"],
        rename={"workclass": "work class", "marital-status": "marital status",
                "capital-gain": "capital gain", "capital-loss": "capital loss",
                "hours-per-week": "hours worked per week", "native-country": "native country"},
        intro="Each record describes a person from the US census.",
        question="Does this person earn more than 50,000 dollars per year?",
    ),
    "diabetes": dict(
        file="diabetes.arff", target="class", positive="tested_positive",
        rename={"preg": "number of pregnancies", "plas": "plasma glucose concentration",
                "pres": "diastolic blood pressure (mm Hg)", "skin": "triceps skin fold thickness (mm)",
                "insu": "2-hour serum insulin (mu U/ml)", "mass": "body mass index",
                "pedi": "diabetes pedigree function", "age": "age"},
        intro="Each record describes a female patient screened for diabetes.",
        question="Does this patient have diabetes?",
    ),
    "credit": dict(
        file="credit-g.arff", target="class", positive="bad",
        rename={"checking_status": "checking account status", "duration": "loan duration (months)",
                "credit_history": "credit history", "purpose": "loan purpose",
                "credit_amount": "credit amount", "savings_status": "savings account status",
                "employment": "years in current employment",
                "installment_commitment": "installment rate (% of disposable income)",
                "personal_status": "sex and marital status", "other_parties": "other debtors or guarantors",
                "residence_since": "years at current residence", "property_magnitude": "most valuable property",
                "other_payment_plans": "other installment plans", "existing_credits": "number of existing credits",
                "num_dependents": "number of dependents", "own_telephone": "has a telephone",
                "foreign_worker": "is a foreign worker"},
        intro="Each record describes a person applying for a bank loan.",
        question="Is this applicant a bad credit risk (likely to default on the loan)?",
    ),
    "heart": dict(
        file="heart-statlog.arff", target="class", positive="present",
        recode={"sex": _codes({0: "female", 1: "male"}),
                "chest": _codes({1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"}),
                "fasting_blood_sugar": _yn,
                "resting_electrocardiographic_results": _codes(
                    {0: "normal", 1: "ST-T wave abnormality", 2: "left ventricular hypertrophy"}),
                "exercise_induced_angina": _yn,
                "slope": _codes({1: "upsloping", 2: "flat", 3: "downsloping"}),
                "thal": _codes({3: "normal", 6: "fixed defect", 7: "reversible defect"})},
        rename={"chest": "chest pain type", "resting_blood_pressure": "resting blood pressure (mm Hg)",
                "serum_cholestoral": "serum cholesterol (mg/dl)",
                "fasting_blood_sugar": "fasting blood sugar above 120 mg/dl",
                "resting_electrocardiographic_results": "resting ECG result",
                "maximum_heart_rate_achieved": "maximum heart rate achieved",
                "exercise_induced_angina": "exercise-induced angina",
                "oldpeak": "ST depression induced by exercise", "slope": "slope of the peak exercise ST segment",
                "number_of_major_vessels": "number of major vessels coloured by fluoroscopy",
                "thal": "thallium stress test result"},
        intro="Each record describes a patient examined for heart disease.",
        question="Does this patient have heart disease?",
    ),
    "churn": dict(
        file="telco-churn.arff", target="Churn", positive="Yes",
        drop=["customerID"],
        recode={"SeniorCitizen": _yn},
        rename={"SeniorCitizen": "senior citizen", "Partner": "has a partner", "Dependents": "has dependents",
                "tenure": "months as a customer", "PhoneService": "phone service",
                "MultipleLines": "multiple phone lines", "InternetService": "internet service",
                "OnlineSecurity": "online security add-on", "OnlineBackup": "online backup add-on",
                "DeviceProtection": "device protection add-on", "TechSupport": "tech support add-on",
                "StreamingTV": "streaming TV", "StreamingMovies": "streaming movies",
                "Contract": "contract type", "PaperlessBilling": "paperless billing",
                "PaymentMethod": "payment method", "MonthlyCharges": "monthly charges (dollars)",
                "TotalCharges": "total charges (dollars)"},
        intro="Each record describes a customer of a telecom company.",
        question="Will this customer churn (cancel their service)?",
    ),
}
DATASETS = list(SPECS)


class Dataset:
    """X: feature frame (object columns = categorical), y: 0/1 array."""

    def __init__(self, name):
        spec = SPECS[name]
        df = read_arff(os.path.join(DATA_DIR, spec["file"]))
        y = (df[spec["target"]].astype(str).str.strip() == spec["positive"]).astype(int).to_numpy()
        X = df.drop(columns=[spec["target"]] + spec.get("drop", []))
        for col, fn in spec.get("recode", {}).items():
            X[col] = fn(X[col])
        X = X.rename(columns=spec.get("rename", {}))
        self.name, self.X, self.y = name, X.reset_index(drop=True), y
        self.intro, self.question = spec["intro"], spec["question"]
        self.cat_cols = [c for c in X.columns if X[c].dtype == object]
        # Fixed test set, shared by every method, seed and shot count.
        rng = np.random.RandomState(TEST_SEED)
        n_test = min(N_TEST, len(y) // 2)  # small tables keep half for the shot pool
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n_pos = min(n_test // 2, len(pos) // 2)
        self.test_idx = np.concatenate([rng.choice(pos, n_pos, replace=False),
                                        rng.choice(neg, n_test - n_pos, replace=False)])
        self.pool_idx = np.setdiff1d(np.arange(len(y)), self.test_idx)
        # Anonymisation maps: column -> f{i}; category value -> c{j} (random order).
        arng = np.random.RandomState(TEST_SEED)
        self.anon_col = {c: f"f{i + 1}" for i, c in enumerate(X.columns)}
        self.anon_val = {}
        for c in self.cat_cols:
            vals = sorted(X[c].dropna().astype(str).unique())
            self.anon_val[c] = {v: f"c{j + 1}" for j, v in enumerate(arng.permutation(vals))}

    def sample_shots(self, k, seed):
        """Class-balanced k-shot sample from the non-test pool, shuffled."""
        if k == 0:
            return np.array([], dtype=int)
        rng = np.random.RandomState(seed * 1000 + k)
        pos = self.pool_idx[self.y[self.pool_idx] == 1]
        neg = self.pool_idx[self.y[self.pool_idx] == 0]
        idx = np.concatenate([rng.choice(pos, k // 2, replace=False), rng.choice(neg, k - k // 2, replace=False)])
        return rng.permutation(idx)

    # ---- text serialisation -------------------------------------------------
    @staticmethod
    def _fmt(v):
        if pd.isna(v):
            return "unknown"
        if isinstance(v, (float, np.floating)):
            return str(int(v)) if float(v).is_integer() else f"{v:.6g}"
        return str(v)

    def row_text(self, i, anon):
        row = self.X.iloc[i]
        parts = []
        for c in self.X.columns:
            v = row[c]
            if anon:
                val = self.anon_val[c].get(str(v), "unknown") if c in self.anon_val and pd.notna(v) else self._fmt(v)
                parts.append(f"- {self.anon_col[c]}: {val}")
            else:
                parts.append(f"- {c}: {self._fmt(v)}")
        return "\n".join(parts)

    def labels(self, anon):
        """(negative word, positive word)"""
        return ("A", "B") if anon else ("No", "Yes")

    def prompt_parts(self, shot_idx, anon, letter_labels=False):
        """Returns (prefix, [suffix per test row]). The prefix (instructions +
        few-shot examples) is identical for all test rows, so its KV cache can
        be computed once and reused. letter_labels=True keeps the real column
        names but answers with A/B instead of No/Yes (diagnostic variant)."""
        neg, pos = self.labels(anon or letter_labels)
        if anon:
            intro = "Each record is a row of a table with features f1, f2, ... and belongs to class A or class B."
            question = "Which class does this record belong to?"
        else:
            intro, question = self.intro, self.question
        tail = f"{question} Answer with {neg} or {pos} only."
        if letter_labels and not anon:
            tail = f"{question} Answer with A (no) or B (yes) only."
        prefix = intro + "\n\n"
        for n, i in enumerate(shot_idx):
            prefix += f"Example {n + 1}:\n{self.row_text(i, anon)}\nAnswer: {pos if self.y[i] else neg}\n\n"
        suffixes = [f"Record to classify:\n{self.row_text(i, anon)}\n\n{tail}" for i in self.test_idx]
        return prefix, suffixes

    # ---- numeric encoding for classical baselines ---------------------------
    def encode(self, train_idx):
        """One-hot + standardise, fitted on the few-shot rows only."""
        Xtr, Xte = self.X.iloc[train_idx], self.X.iloc[self.test_idx]
        num = [c for c in self.X.columns if c not in self.cat_cols]
        med = Xtr[num].median().fillna(0)
        mu, sd = Xtr[num].fillna(med).mean(), Xtr[num].fillna(med).std(ddof=0).replace(0, 1).fillna(1)
        out = []
        for part in (Xtr, Xte):
            blocks = [((part[num].fillna(med) - mu) / sd).to_numpy(dtype=float)]
            for c in self.cat_cols:
                cats = sorted(Xtr[c].dropna().astype(str).unique())
                blocks.append(np.stack([(part[c].astype(str) == v).to_numpy(dtype=float) for v in cats], axis=1)
                              if cats else np.zeros((len(part), 0)))
            out.append(np.concatenate(blocks, axis=1))
        return out[0], self.y[train_idx], out[1], self.y[self.test_idx]


if __name__ == "__main__":  # quick self-check
    for name in DATASETS:
        d = Dataset(name)
        print(f"{name}: rows={len(d.y)} features={d.X.shape[1]} (categorical={len(d.cat_cols)}) "
              f"positive rate={d.y.mean():.2f} test positives={d.y[d.test_idx].sum()}/{len(d.test_idx)}")
        assert len(set(d.sample_shots(64, 0)) & set(d.test_idx)) == 0
    d = Dataset("heart")
    for anon in (False, True):
        prefix, suffixes = d.prompt_parts(d.sample_shots(2, 0), anon)
        print("-" * 60 + "\n" + prefix + suffixes[0])
