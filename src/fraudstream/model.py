"""Loads the trained model and refuses to serve one that does not match its metadata."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost as xgb

from fraudstream.drift import DriftReference, FloatArray

FEATURES: tuple[str, ...] = (*(f"V{i}" for i in range(1, 29)), "Amount")
MODEL_FILE = "model.json"
METADATA_FILE = "metadata.json"


class ModelIntegrityError(RuntimeError):
    """The model file and its metadata do not belong together."""


@dataclass(frozen=True)
class FraudModel:
    version: str
    threshold: float
    reference: DriftReference
    booster: xgb.Booster

    @classmethod
    def load(cls, directory: Path) -> "FraudModel":
        raw = (directory / MODEL_FILE).read_bytes()
        meta = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
        digest = hashlib.sha256(raw).hexdigest()
        if digest != meta["model_sha256"]:
            raise ModelIntegrityError(f"model sha256 is {digest}, expected {meta['model_sha256']}")
        if tuple(meta["features"]) != FEATURES:
            raise ModelIntegrityError("model was trained with a different feature list or order")
        booster = xgb.Booster()
        booster.load_model(bytearray(raw))
        # One thread per call: batches are small, so thread start-up costs more than it saves.
        booster.set_param({"nthread": 1})
        reference = DriftReference(
            edges=np.asarray(meta["drift"]["edges"], dtype=np.float64),
            fractions=np.asarray(meta["drift"]["fractions"], dtype=np.float64),
        )
        return cls(meta["version"], float(meta["threshold"]), reference, booster)

    def score(self, rows: FloatArray) -> FloatArray:
        """Fraud probability for each row; columns must follow FEATURES."""
        return np.asarray(self.booster.inplace_predict(rows), dtype=np.float64)
