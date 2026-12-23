"""Train the model, compare it with baselines, and write the artifact plus an evaluation report.

The number of trees is chosen inside the training part, the thresholds on the validation part.
The test part (the newest 20% of payments) is only scored for the report.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudstream import data
from fraudstream import evaluate as ev
from fraudstream.drift import FloatArray, build_reference
from fraudstream.model import FEATURES, METADATA_FILE, MODEL_FILE

SEED = 7
EARLY_STOPPING_SHARE = 0.2
PARITY_ROWS = 64
MAX_FPR = 0.001  # budget: at most 1 in 1,000 genuine payments is flagged
REVIEW_COST = 5.0  # ASSUMPTION: cost of one manual review, in the dataset's currency
# No random row or column sampling, and one thread: the same data then gives the same model on
# Windows and Linux. With sampling it did not (reports/platform-*.json).
PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 2,
    "nthread": 1,
    "seed": SEED,
}


def _xy(part: pd.DataFrame) -> tuple[FloatArray, ev.IntArray]:
    return (
        part[list(FEATURES)].to_numpy(dtype=np.float64),
        part["Class"].to_numpy(dtype=np.int64),
    )


def fit_xgboost(train: pd.DataFrame, params: dict[str, Any] = PARAMS) -> xgb.Booster:
    """Choose the number of trees on the newest fifth of `train`, then refit on all of it.

    The validation part stays unseen, so its few frauds give an unbiased choice of threshold.
    """
    cut = train["Time"].quantile(1 - EARLY_STOPPING_SHARE)
    older, newer = train[train["Time"] < cut], train[train["Time"] >= cut]
    search = xgb.train(
        params,
        _matrix(older),
        num_boost_round=1500,
        evals=[(_matrix(newer), "newer")],
        early_stopping_rounds=75,
        verbose_eval=False,
    )
    return xgb.train(params, _matrix(train), num_boost_round=search.best_iteration + 1)


def _matrix(part: pd.DataFrame) -> xgb.DMatrix:
    x, y = _xy(part)
    return xgb.DMatrix(x, label=y)


def _model_scores(
    booster: xgb.Booster, split: data.Split
) -> dict[str, tuple[FloatArray, FloatArray]]:
    x_train, y_train = _xy(split.train)
    x_val, x_test = _xy(split.validation)[0], _xy(split.test)[0]
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(x_train, y_train)
    return {
        "xgboost": (
            np.asarray(booster.inplace_predict(x_val), dtype=np.float64),
            np.asarray(booster.inplace_predict(x_test), dtype=np.float64),
        ),
        "logistic_regression": (
            logistic.predict_proba(x_val)[:, 1],
            logistic.predict_proba(x_test)[:, 1],
        ),
        "amount_only": (x_val[:, -1], x_test[:, -1]),
    }


def _pick_thresholds(part: pd.DataFrame, scores: FloatArray) -> dict[str, float]:
    x, y = _xy(part)
    return {
        "fpr_budget": ev.threshold_at_fpr(y, scores, MAX_FPR),
        "cost": ev.cost_threshold(y, scores, x[:, -1], REVIEW_COST),
    }


def _test_metrics(
    part: pd.DataFrame, scores: FloatArray, thresholds: dict[str, float]
) -> dict[str, Any]:
    x, y = _xy(part)
    recall, fpr = ev.recall_and_fpr(y, scores, thresholds["fpr_budget"])
    cost_recall, cost_fpr = ev.recall_and_fpr(y, scores, thresholds["cost"])
    low, high = ev.pr_auc_interval(y, scores)
    return {
        "pr_auc": ev.pr_auc(y, scores),
        "pr_auc_95ci": [low, high],
        "at_fpr_budget": {"recall": recall, "realised_fpr": fpr},
        "at_cost_threshold": {
            "recall": cost_recall,
            "realised_fpr": cost_fpr,
            "flagged": int((scores >= thresholds["cost"]).sum()),
            "cost": ev.policy_cost(y, scores, x[:, -1], thresholds["cost"], REVIEW_COST),
        },
    }


def _served_point(
    part: pd.DataFrame, scores: FloatArray, threshold: float, model: str
) -> dict[str, Any]:
    x, y = _xy(part)
    flagged = scores >= threshold
    recall, fpr = ev.recall_and_fpr(y, scores, threshold)

    def cost(i: ev.IntArray) -> float:
        return ev.policy_cost(y[i], scores[i], x[i, -1], threshold, REVIEW_COST)

    return {
        "model": model,
        "threshold": threshold,
        "recall": recall,
        "recall_95ci": list(
            ev.bootstrap_interval(y, lambda i: float(flagged[i][y[i] == 1].mean()))
        ),
        "precision": float(y[flagged].mean()) if flagged.any() else None,
        "realised_fpr": fpr,
        "flagged": int(flagged.sum()),
        "frauds_caught": int(y[flagged].sum()),
        "cost": cost(np.arange(len(y))),
        "cost_95ci": list(ev.bootstrap_interval(y, cost)),
    }


def _differences(
    part: pd.DataFrame,
    first: tuple[FloatArray, dict[str, float]],
    second: tuple[FloatArray, dict[str, float]],
) -> dict[str, Any]:
    """First model minus second, each at its own thresholds, with paired intervals."""
    x, y = _xy(part)

    def recall(name: str, i: ev.IntArray) -> float:
        a, b = (ev.recall_and_fpr(y[i], s[i], t[name])[0] for s, t in (first, second))
        return a - b

    def cost(i: ev.IntArray) -> float:
        a, b = (
            ev.policy_cost(y[i], s[i], x[i, -1], t["cost"], REVIEW_COST) for s, t in (first, second)
        )
        return a - b

    return {
        "pr_auc": ev.paired_difference(
            y, lambda i: ev.pr_auc(y[i], first[0][i]) - ev.pr_auc(y[i], second[0][i])
        ),
        "recall_at_fpr_budget": ev.paired_difference(y, lambda i: recall("fpr_budget", i)),
        "recall_at_cost_threshold": ev.paired_difference(y, lambda i: recall("cost", i)),
        "cost_at_cost_threshold": ev.paired_difference(y, cost),
    }


def _describe(part: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": len(part),
        "frauds": int(part["Class"].sum()),
        "time_from": float(part["Time"].min()),
        "time_to": float(part["Time"].max()),
    }


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


def _save_model(
    booster: xgb.Booster, model_dir: Path, train: pd.DataFrame, threshold: float, dataset_sha: str
) -> str:
    model_dir.mkdir(parents=True, exist_ok=True)
    raw = bytes(booster.save_raw(raw_format="json"))
    digest = hashlib.sha256(raw).hexdigest()
    (model_dir / MODEL_FILE).write_bytes(raw)
    reference = build_reference(_xy(train)[0])
    version = f"xgb-{digest[:12]}"
    _write_json(
        model_dir / METADATA_FILE,
        {
            "version": version,
            "model_sha256": digest,
            "dataset_sha256": dataset_sha,
            "features": list(FEATURES),
            "threshold": threshold,
            "params": PARAMS,
            "trees": booster.num_boosted_rounds(),
            "drift": {
                "edges": reference.edges.tolist(),
                "fractions": reference.fractions.tolist(),
            },
        },
    )
    return version


def _save_parity_sample(model_dir: Path, part: pd.DataFrame, scores: FloatArray) -> None:
    """Rows with the scores training saw: the riskiest ones plus an even spread of the rest."""
    order = np.argsort(-scores, kind="stable")
    spread = np.linspace(0, len(order) - 1, PARITY_ROWS // 2).astype(int)
    picked = np.unique(np.concatenate([order[: PARITY_ROWS // 2], order[spread]]))
    sample = {"rows": _xy(part)[0][picked].tolist(), "scores": scores[picked].tolist()}
    _write_json(model_dir / "parity_sample.json", sample)


def train_and_report(
    frame: pd.DataFrame, model_dir: Path, report_path: Path, dataset_sha: str
) -> dict[str, Any]:
    split = data.time_split(frame)
    booster = fit_xgboost(split.train)
    scores = _model_scores(booster, split)
    thresholds = {name: _pick_thresholds(split.validation, s[0]) for name, s in scores.items()}
    _save_parity_sample(model_dir, split.test, scores["xgboost"][1])
    x_test, y_test = _xy(split.test)
    xgboost, logistic = (
        (scores[name][1], thresholds[name]) for name in ("xgboost", "logistic_regression")
    )
    report: dict[str, Any] = {
        "model_version": _save_model(
            booster, model_dir, split.train, thresholds["xgboost"]["cost"], dataset_sha
        ),
        "dataset_sha256": dataset_sha,
        "served_operating_point": _served_point(
            split.test, xgboost[0], xgboost[1]["cost"], "xgboost"
        ),
        "xgboost_minus_logistic_regression": _differences(split.test, xgboost, logistic),
        "max_fpr_budget": MAX_FPR,
        "review_cost_assumption": REVIEW_COST,
        "split": {
            name: _describe(getattr(split, name)) for name in ("train", "validation", "test")
        },
        "thresholds": thresholds,
        "test": {
            name: _test_metrics(split.test, s[1], thresholds[name]) for name, s in scores.items()
        },
        "test_cost_if_nothing_is_flagged": float(x_test[y_test == 1, -1].sum()),
        "test_calibration": {
            name: ev.calibration(y_test, scores[name][1])
            for name in ("xgboost", "logistic_regression")
        },
    }
    _write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data.DEFAULT_PATH)
    parser.add_argument("--model-dir", type=Path, default=Path("out/models"))
    parser.add_argument("--report", type=Path, default=Path("out/model_evaluation.json"))
    args = parser.parse_args()
    frame = data.load(data.download(args.data))
    train_and_report(frame, args.model_dir, args.report, data.SHA256)


if __name__ == "__main__":
    main()
