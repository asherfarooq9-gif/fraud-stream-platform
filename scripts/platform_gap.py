"""Why did the same training code give another model elsewhere, and does it matter?

Trains as shipped (no random sampling), then with the row/column sampling used earlier, at
different thread counts and seeds. Run it on two systems and compare the files. These runs only
describe noise: none of them is ever selected.
"""

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudstream import data
from fraudstream import evaluate as ev
from fraudstream.model import FEATURES
from fraudstream.train import MAX_FPR, PARAMS, fit_xgboost

SAMPLING = {"subsample": 0.8, "colsample_bytree": 0.8}


def measure(split: data.Split, changes: dict[str, Any]) -> dict[str, Any]:
    booster = fit_xgboost(split.train, {**PARAMS, **changes})

    def scores(part: pd.DataFrame) -> Any:
        return np.asarray(booster.inplace_predict(part[list(FEATURES)].to_numpy()), np.float64)

    validation, test = scores(split.validation), scores(split.test)
    y = split.test["Class"].to_numpy()
    threshold = ev.threshold_at_fpr(split.validation["Class"].to_numpy(), validation, MAX_FPR)
    return {
        "trees": booster.num_boosted_rounds(),
        "scores_sha256": hashlib.sha256(test.round(6).tobytes()).hexdigest()[:16],
        "pr_auc": ev.pr_auc(y, test),
        "recall_at_fpr_budget": ev.recall_and_fpr(y, test, threshold)[0],
    }


def main() -> None:
    split = data.time_split(data.load(data.download()))
    seeds = [measure(split, {**SAMPLING, "seed": s}) for s in range(100, 110)]
    values = [s["pr_auc"] for s in seeds]
    report = {
        "system": platform.system(),
        "as_shipped": measure(split, {}),
        "sampling_by_threads": {n: measure(split, {**SAMPLING, "nthread": n}) for n in (1, 2, 4)},
        "sampling_with_ten_seeds": {
            "pr_auc_min": min(values),
            "pr_auc_max": max(values),
            "pr_auc_std": float(np.std(values, ddof=1)),
            "runs": seeds,
        },
    }
    path = Path(f"out/platform-{platform.system().lower()}.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
