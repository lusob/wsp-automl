"""A backend that plays the LLM without calling one: writes a fixed hand-designed circuit and runs try.py."""

import subprocess
import sys
from pathlib import Path

CLASSIFY = '''
import numpy as np
import lib
df, Xz, y = lib.load_train()
K, n = lib.N_OUT, lib.N_IN
# pass-through units relu(x), relu(-x); logits = nearest class centroid (descriptive means only)
net = lib.Net([2 * n], act="relu")
for j in range(n):
    net.W[0][j, j] = 1.0;  net.describe(0, j, f"{lib.FEATURES[j]} above its mean")
    net.W[0][n + j, j] = -1.0; net.describe(0, n + j, f"{lib.FEATURES[j]} below its mean")
for k in range(K):
    mu = Xz[y == k].mean(0)
    net.W[1][k, :n] = mu
    net.W[1][k, n:] = -mu
    net.b[1][k] = -0.5 * float(mu @ mu)
net.save()
'''

REGRESS = '''
import numpy as np
import lib
df, Xz, y = lib.load_train()
n = lib.N_IN
net = lib.Net([2 * n], act="relu")
for j in range(n):
    net.W[0][j, j] = 1.0; net.W[0][n + j, j] = -1.0
    c = np.corrcoef(Xz[:, j], y)[0, 1] if Xz[:, j].std() > 0 else 0.0
    slope = 0.5 * c * y.std()
    net.W[1][0, j] = slope; net.W[1][0, n + j] = -slope
net.b[1][0] = y.mean()
net.save()
'''


class FakeBackend:
    name = "fake"

    def __init__(self, tries: int = 1, source: str | None = None):
        self.tries = tries
        self.source = source
        self.outputs: list[str] = []

    def run(self, workspace: Path, harness: Path, prompt, model, max_usd, timeout_s, log=print, effort=None):
        import json
        task = json.loads((workspace / "spec.json").read_text())["task"]
        src = self.source or (CLASSIFY if task == "classification" else REGRESS)
        (workspace / "build.py").write_text(src)
        for _ in range(self.tries):
            r = subprocess.run([sys.executable, "try.py"], cwd=workspace, capture_output=True, text=True)
            self.outputs.append(r.stdout + r.stderr)
        (workspace / "CIRCUIT.md").write_text("Nearest-centroid circuit (test fixture).")
        return {"cost_usd": 0.0, "error": None, "turns": 1}
