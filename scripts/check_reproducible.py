"""Retrain from the raw data and compare with the committed model and report.

Exits 1 unless the thresholds match and every test payment gets the same score. The model files
are not compared byte for byte; if they differ, the fields that differ are printed.
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fraudstream import data
from fraudstream.model import FEATURES, MODEL_FILE, FraudModel
from fraudstream.train import train_and_report

TOLERANCE = 1e-6  # training is deterministic; this only covers floating-point rounding
MODELS, REPORT = Path("models"), Path("reports/model_evaluation.json")


def differences(old: Any, new: Any, name: str = "") -> set[str]:
    """Names of the fields whose values differ between two JSON documents."""
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        return set().union(*(differences(old[k], new[k], k) for k in old))
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return set().union(*(differences(a, b, name) for a, b in zip(old, new, strict=True)))
    return set() if old == new else {name}


def main() -> int:
    committed = json.loads(REPORT.read_text(encoding="utf-8"))
    frame = data.load(data.download())
    rows = data.time_split(frame).test[list(FEATURES)].to_numpy(dtype=np.float64)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        again = train_and_report(frame, folder, folder / "report.json", data.SHA256)
        gap = float(
            np.abs(FraudModel.load(MODELS).score(rows) - FraudModel.load(folder).score(rows)).max()
        )
        fields = differences(*(json.loads((d / MODEL_FILE).read_bytes()) for d in (MODELS, folder)))
    close = gap <= TOLERANCE and again["split"] == committed["split"]
    for model, thresholds in committed["thresholds"].items():
        for name, value in thresholds.items():
            close &= abs(value - again["thresholds"][model][name]) <= TOLERANCE
        print(
            f"{model} PR-AUC: committed {committed['test'][model]['pr_auc']:.6f}, "
            f"retrained {again['test'][model]['pr_auc']:.6f}"
        )
        close &= (
            abs(committed["test"][model]["pr_auc"] - again["test"][model]["pr_auc"]) <= TOLERANCE
        )
    print(f"largest score difference on {len(rows)} test payments: {gap:.2e}")
    print(f"model file fields that differ: {sorted(fields) or 'none'}")
    return 0 if close else 1


if __name__ == "__main__":
    sys.exit(main())
