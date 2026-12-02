from __future__ import annotations

import numpy as np

from .net import MLP, softmax


def evaluate(net: MLP, Xz: np.ndarray, y: np.ndarray, task: str, n_classes: int = 0) -> dict:
    out = net.forward(Xz)
    if task == "classification":
        p = softmax(out)
        pred = p.argmax(1)
        acc = float((pred == y).mean())
        recalls = [float((pred[y == k] == k).mean()) for k in range(n_classes) if (y == k).any()]
        ll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))))
        cm = np.zeros((n_classes, n_classes), dtype=int)
        np.add.at(cm, (y, pred), 1)
        return {"accuracy": acc, "balanced_accuracy": float(np.mean(recalls)), "log_loss": ll,
                "confusion": cm.tolist(), "selection": acc - 1e-3 * min(ll, 10.0)}
    pred = out[:, 0]
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss = float(np.sum((y - y.mean()) ** 2)) or 1.0
    r2 = 1 - float(np.sum(resid**2)) / ss
    return {"rmse": rmse, "mae": float(np.mean(np.abs(resid))), "r2": r2, "selection": r2}


def per_example_loss(net: MLP, Xz: np.ndarray, y: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    out = net.forward(Xz)
    if task == "classification":
        p = softmax(out)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1)), p
    return (y - out[:, 0]) ** 2, out[:, 0]
