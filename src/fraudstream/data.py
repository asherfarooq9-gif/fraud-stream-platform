"""Download, check and split the ULB credit card fraud dataset (OpenML 1597)."""

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraudstream.model import FEATURES

URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
SHA256 = "b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d"
DEFAULT_PATH = Path("data/creditcard.pq")
TRAIN_END, VALIDATION_END = 0.6, 0.8


class DataContractError(ValueError):
    """The dataset is not the one this project was built for."""


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def download(path: Path = DEFAULT_PATH, url: str = URL, sha256: str = SHA256) -> Path:
    """Fetch the file once. It only appears at `path` after its checksum has been verified."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as src, partial.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(src, out)
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    if digest != sha256:
        partial.unlink()
        raise DataContractError(f"dataset sha256 is {digest}, expected {sha256}")
    partial.replace(path)
    return path


def load(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = sorted({*FEATURES, "Time", "Class"} - set(frame.columns))
    if missing:
        raise DataContractError(f"dataset is missing columns: {missing}")
    frame = frame[["Time", *FEATURES, "Class"]].astype({"Class": int})
    if frame.isna().any().any():
        raise DataContractError("dataset contains null values")
    # Exact copies (same second, same 29 values) would be counted twice in the metrics.
    return frame.drop_duplicates().sort_values("Time", kind="stable", ignore_index=True)


def time_split(frame: pd.DataFrame) -> Split:
    """Oldest 60% / next 20% / newest 20%. A single timestamp never spans two parts."""
    ordered = frame["Time"].sort_values(ignore_index=True)
    train_end = ordered.iloc[int(len(ordered) * TRAIN_END)]
    validation_end = ordered.iloc[int(len(ordered) * VALIDATION_END)]
    time = frame["Time"]
    return Split(
        train=frame[time < train_end],
        validation=frame[(time >= train_end) & (time < validation_end)],
        test=frame[time >= validation_end],
    )
