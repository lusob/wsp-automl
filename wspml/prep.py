"""Fixed, visible preprocessing that is part of every model.

Numeric columns: median imputation + z-score with train statistics.
Categorical columns (object/category/bool): one-hot over the most frequent levels.
The LLM sees the mapping (``spec``) and writes weights in z-space, using helpers that
convert raw thresholds (e.g. "glucose > 140") to z units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_LEVELS = 12


def to_frame(X, feature_names=None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=names)


class Preprocessor:
    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.columns = [str(c) for c in df.columns]
        self.features: list[dict] = []
        for c in df.columns:
            s = df[c]
            if s.dtype.kind in "biuf" and s.dtype.kind != "b":
                s = s.astype(float)
                med = float(np.nanmedian(s)) if s.notna().any() else 0.0
                filled = s.fillna(med)
                mean, std = float(filled.mean()), float(filled.std(ddof=0))
                std = std if std > 1e-12 else 1.0
                self.features.append({"name": str(c), "column": str(c), "kind": "numeric",
                                      "median": med, "mean": mean, "std": std})
            else:
                levels = s.astype(str).value_counts().index[:MAX_LEVELS].tolist()
                for lv in levels:
                    self.features.append({"name": f"{c}={lv}", "column": str(c), "kind": "onehot", "level": lv})
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        out = np.zeros((len(df), len(self.features)))
        for j, f in enumerate(self.features):
            s = df[f["column"]]
            if f["kind"] == "numeric":
                v = pd.to_numeric(s, errors="coerce").astype(float).fillna(f["median"]).to_numpy()
                out[:, j] = (v - f["mean"]) / f["std"]
            else:
                out[:, j] = (s.astype(str).to_numpy() == f["level"]).astype(float)
        return out

    def state(self) -> dict:
        return {"columns": self.columns, "features": self.features}

    @classmethod
    def from_state(cls, st: dict) -> "Preprocessor":
        p = cls()
        p.columns, p.features = st["columns"], st["features"]
        return p
