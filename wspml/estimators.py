"""scikit-learn style estimators whose weights are written by an LLM."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split

from .brew import BrewConfig, brew
from .net import MLP, softmax
from .prep import Preprocessor, to_frame
from .profile import profile_markdown


class _WSPBase(BaseEstimator):
    _task = ""

    def __init__(self, model: str = "claude-opus-5-5", backend: str = "cli", max_tries: int = 15, max_usd: float = 5.0,
                 timeout_min: float = 40.0, effort: str | None = "high", val_size: float = 0.25,
                 small_data_rows: int = 100, max_hidden: int = 64, max_layers: int = 2, random_state: int = 0,
                 workdir: str | None = None, verbose: bool = True, target_name: str = "target",
                 log_file: str | None = None):
        self.model = model
        self.backend = backend
        self.max_tries = max_tries
        self.max_usd = max_usd
        self.timeout_min = timeout_min
        self.effort = effort
        self.val_size = val_size
        self.small_data_rows = small_data_rows
        self.max_hidden = max_hidden
        self.max_layers = max_layers
        self.random_state = random_state
        self.workdir = workdir
        self.verbose = verbose
        self.target_name = target_name
        self.log_file = log_file

    # ---- fitting -------------------------------------------------------------------
    def _encode_y(self, y):
        return np.asarray(y, dtype=float)

    def _spec_extra(self, y_tr) -> dict:
        return {}

    def fit(self, X, y, description: str = "", feature_names=None, X_val=None, y_val=None, _backend=None):
        """Let the LLM write the network for (X, y).

        description: what the problem is, in natural language (units, meaning of columns, what the target means).
        X_val/y_val: optional explicit validation split. Otherwise a stratified split of ``val_size`` is used,
        or, for fewer than ``small_data_rows`` rows, the training data doubles as validation (in-sample)."""
        df = to_frame(X, feature_names)
        yy = self._encode_y(y)
        small = False
        if X_val is not None:
            df_tr, y_tr = df, yy
            df_va, y_va = to_frame(X_val, feature_names), self._encode_y_known(y_val)
        elif len(df) < self.small_data_rows:
            small = True
            df_tr, y_tr, df_va, y_va = df, yy, df, yy
        else:
            strat = yy if self._task == "classification" else None
            df_tr, df_va, y_tr, y_va = train_test_split(df, yy, test_size=self.val_size,
                                                        random_state=self.random_state, stratify=strat)
        df_tr, df_va = df_tr.reset_index(drop=True), df_va.reset_index(drop=True)

        self.prep_ = Preprocessor().fit(df_tr)
        Xz_tr, Xz_va = self.prep_.transform(df_tr), self.prep_.transform(df_va)
        spec = {"task": self._task, "target_name": self.target_name, "features": self.prep_.features,
                "n_in": len(self.prep_.features), "limits": {"max_hidden": self.max_hidden, "max_layers": self.max_layers},
                **self._spec_extra(y_tr)}
        classes = spec.get("classes")
        prof = profile_markdown(df_tr, y_tr.astype(int) if classes else y_tr, self._task, classes, description,
                                self.target_name, seed=self.random_state)
        train_raw = df_tr.copy()
        train_raw[self.target_name] = [classes[int(k)] for k in y_tr] if classes else y_tr
        cfg = BrewConfig(model=self.model, backend=self.backend, max_tries=self.max_tries, max_usd=self.max_usd,
                         timeout_min=self.timeout_min, effort=self.effort, max_hidden=self.max_hidden,
                         max_layers=self.max_layers, root=Path(self.workdir) if self.workdir else None, verbose=self.verbose,
                         log_file=self.log_file)
        res = brew(spec, prof, train_raw, Xz_tr, y_tr, Xz_va, y_va, df_va, cfg, small, backend=_backend)
        self.net_ = res.net
        self.spec_ = spec
        self.description_ = description
        self.circuit_ = res.circuit
        self.brew_ = {"brew_id": res.brew_id, "best_try": res.best_try, "tries": res.tries, "cost_usd": res.cost_usd,
                      "seconds": res.seconds, "error": res.error, "workspace": str(res.workspace), "small_data": small}
        self.n_features_in_ = df.shape[1]
        return self

    def _encode_y_known(self, y):
        return self._encode_y(y)

    def _z(self, X) -> np.ndarray:
        return self.prep_.transform(to_frame(X, self.prep_.columns if not isinstance(X, pd.DataFrame) else None))

    def decision_function(self, X) -> np.ndarray:
        return self.net_.forward(self._z(X))

    # ---- explanation -------------------------------------------------------------------
    def explain(self, X=None, top: int = 5) -> str:
        """What each hidden unit computes (as described by the LLM), plus its CIRCUIT.md.
        With X, also lists the most active units for the first row of X."""
        net = self.net_
        lines = [f"WSP {self._task} model: {' -> '.join(map(str, net.sizes))} ({net.act}), {net.n_params} parameters,"
                 f" written by {self.model} (best of {len(self.brew_['tries'])} tries)."]
        for li, units in enumerate(net.units):
            lines.append(f"\nHidden layer {li + 1}:")
            for u in range(net.W[li].shape[0]):
                if u in units:
                    lines.append(f"  u{u}: {units[u]}")
            unused = [u for u in range(net.W[li].shape[0]) if u not in units and np.any(net.W[li][u])]
            if unused:
                lines.append(f"  (undescribed active units: {unused})")
        if self.circuit_:
            lines += ["", "CIRCUIT.md:", self.circuit_.strip()]
        if X is not None:
            z = self._z(X)[:1]
            for li, h in enumerate(net.hidden(z)):
                order = np.argsort(-np.abs(h[0]))[:top]
                desc = net.units[li] if li < len(net.units) else {}
                lines.append(f"\nMost active units in layer {li + 1} for this row:")
                lines += [f"  u{u} = {h[0, u]:.3f}  {desc.get(int(u), '')}" for u in order if h[0, u] != 0]
        return "\n".join(lines)

    # ---- persistence -------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        meta = {"task": self._task, "params": self.get_params(), "spec": self.spec_, "prep": self.prep_.state(),
                "net_meta": self.net_.meta(), "circuit": self.circuit_, "brew": self.brew_, "description": self.description_}
        np.savez(Path(path), **self.net_.to_npz_dict("net_"), meta=np.array(json.dumps(meta, default=str)))

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        meta = json.loads(str(data["meta"]))
        klass = WSPClassifier if meta["task"] == "classification" else WSPRegressor
        if cls not in (_WSPBase, klass):
            raise TypeError(f"{path} holds a {klass.__name__}")
        est = klass(**meta["params"])
        est.net_ = MLP.from_npz(data, "net_", meta["net_meta"])
        est.prep_ = Preprocessor.from_state(meta["prep"])
        est.spec_, est.circuit_, est.brew_ = meta["spec"], meta["circuit"], meta["brew"]
        est.description_ = meta.get("description", "")
        est.n_features_in_ = len(est.prep_.columns)
        if klass is WSPClassifier:
            est.classes_ = np.array(meta["spec"]["classes_raw"])
        return est

    def to_onnx(self, path: str | Path) -> None:
        from .export import to_onnx
        to_onnx(self, path)

    # ---- warm start ------------------------------------------------------------------
    def finetune(self, X, y, epochs: int = 200, lr: float = 3e-3, weight_decay: float = 0.0, X_val=None, y_val=None,
                 seed: int = 0):
        """Return a copy fine-tuned with Adam, starting from the LLM-written weights. History in ``history_``."""
        from .finetune import finetune_mlp
        est = copy.deepcopy(self)
        yv = None if y_val is None else self._encode_y_known(y_val)
        est.net_, est.history_ = finetune_mlp(self.net_, self._z(X), self._encode_y_known(y), self._task,
                                              epochs=epochs, lr=lr, weight_decay=weight_decay,
                                              X_val=None if X_val is None else self._z(X_val), y_val=yv, seed=seed)
        return est


class WSPClassifier(ClassifierMixin, _WSPBase):
    _task = "classification"

    def _encode_y(self, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        return np.searchsorted(self.classes_, y).astype(int)

    def _encode_y_known(self, y):
        y = np.asarray(y)
        idx = np.searchsorted(self.classes_, y)
        if np.any(idx >= len(self.classes_)) or np.any(self.classes_[np.minimum(idx, len(self.classes_) - 1)] != y):
            raise ValueError("y contains labels not seen in fit")
        return idx.astype(int)

    def _spec_extra(self, y_tr) -> dict:
        return {"classes": [str(c) for c in self.classes_], "classes_raw": self.classes_.tolist(), "n_out": len(self.classes_)}

    def predict_proba(self, X) -> np.ndarray:
        return softmax(self.decision_function(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.decision_function(X).argmax(1)]


class WSPRegressor(RegressorMixin, _WSPBase):
    _task = "regression"

    def _spec_extra(self, y_tr) -> dict:
        return {"n_out": 1, "y_mean": float(np.mean(y_tr)), "y_std": float(np.std(y_tr) or 1.0)}

    def predict(self, X) -> np.ndarray:
        return self.decision_function(X)[:, 0]
