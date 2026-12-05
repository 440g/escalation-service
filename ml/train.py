"""Train the failure-risk classifier on TAU-USI conversation prefixes.

The split is made on task groups (all annotations of a task stay together) before
prefixes are generated, so no task leaks between train and test."""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from pheacs.risk import featurize, prefix

CHECKPOINTS = (1, 2, 3)


def load(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    return [
        {"id": cid, "group": re.sub(r"_ann\d+$", "", cid), "label": int(c["reward"] == 0), "messages": c["conversation"]}
        for cid, c in data.items()
    ]


def expand(convs: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts, labels, ks = [], [], []
    for c in convs:
        for k in CHECKPOINTS:
            p = prefix(c["messages"], k)
            if p is not None:
                texts.append(featurize(p))
                labels.append(c["label"])
                ks.append(k)
    return texts, np.array(labels), np.array(ks)


def build_model(seed: int):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 1), min_df=2, max_features=20000, sublinear_tf=True),
        LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed),
    )


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "failure_prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "score_min": float(p.min()),
        "score_max": float(p.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tau_bench_tasks_unified.json")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.25)
    args = ap.parse_args()

    convs = load(args.data)
    split = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(split.split(convs, groups=[c["group"] for c in convs]))
    train, test = [convs[i] for i in train_idx], [convs[i] for i in test_idx]

    x_train, y_train, _ = expand(train)
    x_test, y_test, k_test = expand(test)
    model = build_model(args.seed).fit(x_train, y_train)
    p_test = model.predict_proba(x_test)[:, 1]

    report = {
        "seed": args.seed,
        "train_conversations": len(train),
        "test_conversations": len(test),
        "train_prefixes": len(x_train),
        "test_prefixes": len(x_test),
        "pooled": metrics(y_test, p_test),
        "per_checkpoint": {int(k): metrics(y_test[k_test == k], p_test[k_test == k]) for k in CHECKPOINTS},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "risk.joblib")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "split.json").write_text(json.dumps({"train": [c["id"] for c in train], "test": [c["id"] for c in test]}))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
