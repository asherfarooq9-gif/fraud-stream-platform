"""Retrain from the raw data and compare with the committed report. Exits 1 if they differ."""

import json
import sys
import tempfile
from pathlib import Path

from fraudstream import data
from fraudstream.train import train_and_report

TOLERANCE = 0.02  # another operating system or CPU may build slightly different trees


def main() -> int:
    committed = json.loads(Path("reports/model_evaluation.json").read_text(encoding="utf-8"))
    frame = data.load(data.download())
    with tempfile.TemporaryDirectory() as folder:
        again = train_and_report(frame, Path(folder), Path(folder) / "report.json", data.SHA256)
    same_split = again["split"] == committed["split"]
    close = True
    for name, metrics in committed["test"].items():
        for path in (("pr_auc",), ("at_fpr_budget", "recall")):
            old, new = metrics, again["test"][name]
            for part in path:
                old, new = old[part], new[part]
            close &= abs(old - new) <= TOLERANCE
            print(f"{name} {'.'.join(path)}: committed {old:.4f}, retrained {new:.4f}")
    print(
        f"same split: {same_split}, same model file: "
        f"{again['model_version'] == committed['model_version']}"
    )
    return 0 if same_split and close else 1


if __name__ == "__main__":
    sys.exit(main())
