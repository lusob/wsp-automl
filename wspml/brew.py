"""The brewing loop: prepare an isolated workspace, let the LLM write the network, keep the best try.

Data separation:
- workspace/  : what the LLM sees — BRIEF.md, spec.json, train.csv (+ z/y arrays), lib.py, build.py, explore.py,
                check.py, try.py.
- harness/    : validation arrays, the budget counter and the snapshot of every try. Denied to the agent.
- the test set never leaves the caller's process.
"""

from __future__ import annotations

import json
import secrets
import shutil
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import get_backend
from .brief import BREW_PROMPT, brief_markdown
from .metrics import evaluate
from .net import MLP

DEFAULT_ROOT = Path.home() / ".cache" / "wspml" / "brews"

STARTER_BUILD = '''"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
# ... set net.W[0], net.b[0], net.W[1], net.b[1] on purpose, and net.describe(...) each hidden unit ...
net.save()
'''

STARTER_EXPLORE = '''"""explore.py — free data analysis on the training split (descriptive statistics only)."""
import numpy as np
import pandas as pd
import lib

df, Xz, y = lib.load_train()
print(df.describe().T)
'''


@dataclass
class BrewConfig:
    model: str = "claude-opus-5-5"
    backend: str = "cli"
    max_tries: int = 15
    max_usd: float = 5.0
    timeout_min: float = 40.0
    effort: str | None = "high"
    max_hidden: int = 64
    max_layers: int = 2
    build_timeout_s: float = 120.0
    root: Path | None = None
    verbose: bool = True
    log_file: str | None = None


@dataclass
class BrewResult:
    net: MLP
    workspace: Path
    tries: list[dict] = field(default_factory=list)
    best_try: int = 0
    cost_usd: float | None = None
    seconds: float = 0.0
    error: str | None = None
    circuit: str = ""
    brew_id: str = ""


def _template(name: str) -> str:
    return resources.files("wspml.templates").joinpath(name).read_text()


def prepare_workspace(root: Path, brew_id: str, spec: dict, profile_md: str, train_raw: pd.DataFrame,
                      Xz_train: np.ndarray, y_train: np.ndarray, Xz_val: np.ndarray, y_val: np.ndarray,
                      val_raw: pd.DataFrame, cfg: BrewConfig, small_data: bool) -> tuple[Path, Path]:
    base = root / brew_id
    ws, hz = base / "workspace", base / "harness"
    ws.mkdir(parents=True)
    (hz / "tries").mkdir(parents=True)

    (ws / "BRIEF.md").write_text(brief_markdown(spec, profile_md, cfg.max_tries, small_data))
    (ws / "spec.json").write_text(json.dumps(spec, indent=1))
    train_raw.to_csv(ws / "train.csv", index=False)
    np.save(ws / "train_z.npy", Xz_train)
    np.save(ws / "train_y.npy", y_train)
    (ws / "lib.py").write_text(_template("lib.py"))
    (ws / "build.py").write_text(STARTER_BUILD)
    (ws / "explore.py").write_text(STARTER_EXPLORE)
    for cmd in ("check", "try"):
        (ws / f"{cmd}.py").write_text(
            f'"""{cmd}.py — provided by wspml, do not edit."""\nfrom wspml.workspace_cli import main\nmain({cmd!r}, {str(hz)!r}, {str(ws)!r})\n')

    np.savez(hz / "val.npz", Xz=Xz_val, y=y_val)
    val_raw.to_csv(hz / "val_raw.csv", index=False)
    cfg_h = {"task": spec["task"], "n_in": spec["n_in"], "n_out": spec["n_out"], "classes": spec.get("classes"),
             "y_train_mean": spec.get("y_mean"), "budget": cfg.max_tries, "max_hidden": cfg.max_hidden,
             "max_layers": cfg.max_layers, "timeout_s": cfg.build_timeout_s}
    (hz / "config.json").write_text(json.dumps(cfg_h))
    return ws, hz


def select_best(hz: Path, spec: dict, Xz_val: np.ndarray, y_val: np.ndarray) -> tuple[MLP | None, int, list[dict]]:
    """Re-score every snapshot in the parent process (never trust the printed numbers)."""
    best, best_i, best_s, tries = None, 0, -np.inf, []
    for d in sorted((hz / "tries").iterdir()):
        try:
            net = MLP.load(d / "weights.npz")
            net.validate(spec["n_in"], spec["n_out"], spec["limits"]["max_hidden"], spec["limits"]["max_layers"])
        except Exception:  # noqa: BLE001
            continue
        m = evaluate(net, Xz_val, y_val, spec["task"], spec["n_out"])
        m.pop("confusion", None)
        tries.append({"try": int(d.name), **m})
        if m["selection"] > best_s:
            best, best_i, best_s = net, int(d.name), m["selection"]
    return best, best_i, tries


def brew(spec: dict, profile_md: str, train_raw: pd.DataFrame, Xz_train, y_train, Xz_val, y_val, val_raw,
         cfg: BrewConfig, small_data: bool, backend=None) -> BrewResult:
    root = Path(cfg.root) if cfg.root else DEFAULT_ROOT
    brew_id = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    ws, hz = prepare_workspace(root, brew_id, spec, profile_md, train_raw, Xz_train, y_train,
                               Xz_val, y_val, val_raw, cfg, small_data)
    if cfg.log_file:
        _fh = open(cfg.log_file, "a", buffering=1)

        def log(*a, **k):
            print(*a, file=_fh)
    else:
        log = print if cfg.verbose else (lambda *a, **k: None)
    log(f"[wspml] brew {brew_id}: workspace {ws}")
    backend = backend or get_backend(cfg.backend)
    t0 = time.time()
    out = backend.run(ws, hz, BREW_PROMPT, cfg.model, cfg.max_usd, cfg.timeout_min * 60, log=log, effort=cfg.effort)
    seconds = time.time() - t0
    net, best_i, tries = select_best(hz, spec, Xz_val, y_val)
    if net is None:
        raise RuntimeError(f"the brew produced no valid try (backend error: {out.get('error')}); workspace: {ws}")
    circuit = (ws / "CIRCUIT.md").read_text()[:6000] if (ws / "CIRCUIT.md").exists() else ""
    shutil.copy(hz / "tries" / f"{best_i:02d}" / "build.py", hz.parent / "best_build.py")
    res = BrewResult(net=net, workspace=ws, tries=tries, best_try=best_i, cost_usd=out.get("cost_usd"),
                     seconds=seconds, error=out.get("error"), circuit=circuit, brew_id=brew_id)
    (hz.parent / "result.json").write_text(json.dumps(
        {"brew_id": brew_id, "best_try": best_i, "tries": tries, "cost_usd": res.cost_usd, "seconds": seconds,
         "error": res.error, "turns": out.get("turns")}, indent=1))
    log(f"[wspml] done in {seconds / 60:.1f} min, {len(tries)} tries, best = try {best_i}, cost ${res.cost_usd}")
    return res
