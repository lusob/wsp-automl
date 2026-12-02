"""Run LLM-written scripts in an isolated subprocess.

Isolation (best effort, Linux): no network (``unshare -rn`` when available), CPU-time and
address-space rlimits, wall-clock timeout, minimal environment, cwd = the brew workspace.
A static check rejects code that imports fitting/optimisation libraries, solves least squares,
spawns processes, or touches the harness folder (validation data, budget counter).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

FORBIDDEN = [
    (r"\b(import|from)\s+(sklearn|scipy|torch|tensorflow|keras|jax|statsmodels|xgboost|lightgbm|catboost|optuna|hyperopt)\b",
     "fitting/optimisation libraries are not allowed: write the weights yourself"),
    (r"\blinalg\s*\.\s*(lstsq|solve|pinv|inv|tensorsolve|tensorinv)\b", "solving for weights (least squares / inverse) is not allowed"),
    (r"\bpolyfit\b|\bcurve_fit\b|\bminimize\b|\bLinearRegression\b|\bLogisticRegression\b", "fitting routines are not allowed"),
    (r"\b(subprocess|socket|urllib|requests|http\.client|ctypes|multiprocessing)\b", "processes/network are not allowed"),
    (r"\bos\s*\.\s*(system|popen|exec\w*|spawn\w*|fork)\b", "processes are not allowed"),
    (r"harness", "the harness folder is off limits"),
    (r"\b(eval|exec)\s*\(", "eval/exec are not allowed"),
]


def static_check(source: str) -> list[str]:
    problems = []
    for pat, msg in FORBIDDEN:
        m = re.search(pat, source)
        if m:
            line = source[: m.start()].count("\n") + 1
            problems.append(f"line {line}: `{m.group(0)}` — {msg}")
    return problems


@lru_cache(maxsize=1)
def _netns_available() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("unshare") is None:
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str
    reason: str = ""


def run_guarded(script: str | Path, cwd: str | Path, timeout: float = 120, mem_mb: int = 3072,
                check: bool = True, extra_sources: list[Path] | None = None) -> RunResult:
    cwd = Path(cwd)
    script = Path(script)
    path = script if script.is_absolute() else cwd / script
    if not path.exists():
        return RunResult(False, "", "", f"{script} does not exist")
    if check:
        problems = []
        for p in [path] + [s for s in (extra_sources or []) if s.exists()]:
            problems += [f"{p.name} {x}" for x in static_check(p.read_text())]
        if problems:
            return RunResult(False, "", "", "static check failed:\n" + "\n".join(problems))

    def limits():  # runs in the child before exec
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
        cpu = int(timeout) + 5
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(cwd), "LANG": "C.UTF-8",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    cmd = [sys.executable, "-E", "-s", str(path)]
    if _netns_available():
        cmd = ["unshare", "-rn"] + cmd
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                           preexec_fn=limits if os.name == "posix" else None)
    except subprocess.TimeoutExpired as e:
        return RunResult(False, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""),
                         "", f"timed out after {timeout}s")
    return RunResult(p.returncode == 0, p.stdout[-20000:], p.stderr[-8000:],
                     "" if p.returncode == 0 else f"exit code {p.returncode}")
