"""Short gradient fine-tuning (Adam) starting from LLM-written weights — or from a random init, for comparison."""

from __future__ import annotations

import numpy as np

from .net import MLP


def random_like(net: MLP, seed: int = 0) -> MLP:
    """Same architecture, PyTorch-default-style (Kaiming-uniform) random init."""
    rng = np.random.default_rng(seed)
    W, b = [], []
    for w in net.W:
        bound = 1 / np.sqrt(w.shape[1])
        W.append(rng.uniform(-bound, bound, size=w.shape))
        b.append(rng.uniform(-bound, bound, size=w.shape[0]))
    return MLP(W=W, b=b, act=net.act, units=[{} for _ in net.units])


def finetune_mlp(net: MLP, Xz: np.ndarray, y: np.ndarray, task: str, epochs: int = 200, lr: float = 3e-3,
                 weight_decay: float = 0.0, X_val=None, y_val=None, seed: int = 0, batch_size: int = 64):
    import torch

    torch.manual_seed(seed)
    acts = {"relu": torch.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}
    act = acts[net.act]
    Ws = [torch.nn.Parameter(torch.tensor(w, dtype=torch.float32)) for w in net.W]
    bs = [torch.nn.Parameter(torch.tensor(b, dtype=torch.float32)) for b in net.b]
    opt = torch.optim.Adam(Ws + bs, lr=lr, weight_decay=weight_decay)
    X = torch.tensor(Xz, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long if task == "classification" else torch.float32)
    Xv = None if X_val is None else torch.tensor(X_val, dtype=torch.float32)
    Yv = None if y_val is None else torch.tensor(y_val, dtype=torch.long if task == "classification" else torch.float32)

    def fwd(x):
        h = x
        for w, b in zip(Ws[:-1], bs[:-1]):
            h = act(h @ w.T + b)
        return h @ Ws[-1].T + bs[-1]

    def loss_fn(out, t):
        if task == "classification":
            return torch.nn.functional.cross_entropy(out, t)
        return torch.nn.functional.mse_loss(out[:, 0], t)

    def metric(out, t):
        if task == "classification":
            return float((out.argmax(1) == t).float().mean())
        return 1 - float(((out[:, 0] - t) ** 2).sum() / ((t - t.mean()) ** 2).sum().clamp_min(1e-12))

    history = []
    gen = torch.Generator().manual_seed(seed)

    def record(ep):
        with torch.no_grad():
            out = fwd(X)
            row = {"epoch": ep, "train_loss": float(loss_fn(out, Y)), "train_metric": metric(out, Y)}
            if Xv is not None:
                ov = fwd(Xv)
                row.update(val_loss=float(loss_fn(ov, Yv)), val_metric=metric(ov, Yv))
            history.append(row)

    record(0)
    n = len(X)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(fwd(X[idx]), Y[idx]).backward()
            opt.step()
        if ep in (1, 2, 5, 10) or ep % 10 == 0 or ep == epochs:
            record(ep)
    out = MLP(W=[w.detach().double().numpy() for w in Ws], b=[b.detach().double().numpy() for b in bs],
              act=net.act, units=net.units)
    return out, history
