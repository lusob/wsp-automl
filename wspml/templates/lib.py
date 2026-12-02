"""lib.py — helpers for writing the network by hand (provided by wspml; do not edit).

    import lib
    spec = lib.spec                       # task, features (input order), classes, limits
    df, Xz, y = lib.load_train()          # raw train DataFrame (incl. target column), z-scored inputs, y
    j = lib.feat("glucose")               # input index of a feature (one-hot: lib.feat("sex=male"))
    lib.z("glucose", 140)                 # raw value -> z units used by the network input
    net = lib.Net([16, 8], act="relu")    # hidden sizes; input/output sizes come from spec
    lib.hinge(net, 0, u, "glucose", 140)  # unit u = relu((z_glucose - z(140)) * scale)
    net.describe(0, u, "glucose above 140 (rises 1 per std)")
    net.save()                            # validates shapes and writes weights.npz
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
spec = json.loads((_HERE / "spec.json").read_text())
FEATURES = [f["name"] for f in spec["features"]]
N_IN = len(FEATURES)
N_OUT = spec["n_out"]
TARGET = spec["target_name"]


def load_train():
    """Return (raw DataFrame incl. target column, Xz matrix [n, N_IN], y array).

    For classification y holds class indices 0..K-1 (names in spec['classes'])."""
    df = pd.read_csv(_HERE / "train.csv")
    Xz = np.load(_HERE / "train_z.npy")
    y = np.load(_HERE / "train_y.npy")
    return df, Xz, y


def feat(name: str) -> int:
    try:
        return FEATURES.index(name)
    except ValueError:
        close = [f for f in FEATURES if name.lower() in f.lower()]
        raise KeyError(f"unknown feature {name!r}; similar: {close[:8]}") from None


def _numeric(name: str) -> dict:
    f = spec["features"][feat(name)]
    if f["kind"] != "numeric":
        raise ValueError(f"{name} is a one-hot input (0/1); use thresholds like 0.5 directly")
    return f


def z(name: str, raw: float) -> float:
    """Raw value of a numeric feature -> z units."""
    f = _numeric(name)
    return (raw - f["mean"]) / f["std"]


def raw(name: str, zval: float) -> float:
    f = _numeric(name)
    return zval * f["std"] + f["mean"]


def per_raw(name: str, slope: float) -> float:
    """Weight on the z input that produces `slope` per one raw unit of the feature."""
    return slope * _numeric(name)["std"]


class Net:
    def __init__(self, hidden: list[int], act: str = "relu"):
        sizes = [N_IN] + list(hidden) + [N_OUT]
        if len(hidden) > spec["limits"]["max_layers"]:
            raise ValueError(f"at most {spec['limits']['max_layers']} hidden layers")
        if any(h > spec["limits"]["max_hidden"] for h in hidden):
            raise ValueError(f"at most {spec['limits']['max_hidden']} units per hidden layer")
        self.act = act
        self.W = [np.zeros((o, i)) for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o) for o in sizes[1:]]
        self.units: list[dict[int, str]] = [dict() for _ in hidden]

    def describe(self, layer: int, unit: int, text: str) -> None:
        """Say what hidden unit `unit` of hidden layer `layer` computes (shown by model.explain())."""
        self.units[layer][int(unit)] = str(text)

    def save(self, path: str = "weights.npz") -> None:
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            if not (np.isfinite(w).all() and np.isfinite(b).all()):
                raise ValueError(f"layer {i} has NaN/inf")
        arrays = {}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
        meta = {"act": self.act, "units": [{str(k): v for k, v in u.items()} for u in self.units]}
        np.savez(_HERE / path, **arrays, meta=np.array(json.dumps(meta)))
        shapes = " -> ".join(str(w.shape[1]) for w in self.W) + f" -> {self.W[-1].shape[0]}"
        n = sum(w.size + b.size for w, b in zip(self.W, self.b))
        print(f"saved {path}: {shapes} ({self.act}), {n} parameters, "
              f"{sum(len(u) for u in self.units)} hidden units described")


def hinge(net: Net, layer: int, unit: int, name: str, raw_threshold: float, scale: float = 1.0, above: bool = True) -> None:
    """First-layer unit = act(scale * (z_x - z_thr)) if above else act(scale * (z_thr - z_x)).

    With relu this is a hinge that is 0 on one side of the threshold and grows linearly
    (scale per std) on the other. Large scale (e.g. 8) makes it a near-step detector."""
    if layer != 0:
        raise ValueError("hinge() sets first-layer units; for deeper layers set net.W[l] yourself")
    j, t = feat(name), z(name, raw_threshold)
    s = scale if above else -scale
    net.W[0][unit, j] = s
    net.b[0][unit] = -s * t
