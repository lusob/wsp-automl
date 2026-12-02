"""Dataset profile: the natural-language + statistics view of the data the LLM reads first."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return str(v)
        return f"{v:.4g}"
    return str(v)


def profile_markdown(df: pd.DataFrame, y: np.ndarray, task: str, classes=None, description: str = "",
                     target_name: str = "target", n_examples: int = 8, seed: int = 0) -> str:
    lines: list[str] = []
    lines.append(f"## Problem\n{description.strip() or '(no description given)'}\n")
    lines.append(f"Task: **{task}**. Training rows visible to you: {len(df)}. Columns: {df.shape[1]}. Target: `{target_name}`.\n")

    if task == "classification":
        counts = pd.Series(y).value_counts().sort_index()
        lines.append("### Class balance (train)")
        for k, c in counts.items():
            lines.append(f"- class {k} = `{classes[k]}`: {c} rows ({c / len(y):.1%})")
        lines.append("")
    else:
        q = np.quantile(y, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
        lines.append(f"### Target distribution (train)\nmean {_fmt(np.mean(y))}, std {_fmt(np.std(y))}, "
                     f"quantiles 0/10/25/50/75/90/100%: {', '.join(_fmt(v) for v in q)}\n")

    lines.append("### Columns")
    num_cols = []
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        if s.dtype.kind in "iuf":
            num_cols.append(c)
            v = s.astype(float)
            q = np.nanquantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) if v.notna().any() else [np.nan] * 7
            row = (f"- `{c}` numeric: mean {_fmt(v.mean())}, std {_fmt(v.std())}, "
                   f"q0/10/25/50/75/90/100 = {', '.join(_fmt(x) for x in q)}; distinct {v.nunique()}")
            if miss:
                row += f"; missing {miss}"
            if task == "classification":
                means = [v[y == k].mean() for k in range(len(classes))]
                row += f"; mean by class: {', '.join(f'{k}:{_fmt(m)}' for k, m in enumerate(means))}"
            else:
                ok = v.notna().to_numpy()
                if ok.sum() > 2 and np.std(v[ok]) > 0:
                    row += f"; corr with target {_fmt(np.corrcoef(v[ok], y[ok])[0, 1])}"
            lines.append(row)
        else:
            vc = s.astype(str).value_counts()
            top = ", ".join(f"{k} ({n})" for k, n in vc.head(8).items())
            row = f"- `{c}` categorical, {len(vc)} levels: {top}"
            if task == "classification":
                parts = []
                for lv in vc.index[:6]:
                    m = (s.astype(str) == lv).to_numpy()
                    dist = np.bincount(y[m], minlength=len(classes)) / max(m.sum(), 1)
                    parts.append(f"{lv}→[{', '.join(f'{d:.2f}' for d in dist)}]")
                row += f"; class share by level: {'; '.join(parts)}"
            lines.append(row)
    lines.append("")

    if len(num_cols) >= 2:
        corr = df[num_cols].astype(float).corr().abs()
        pairs = []
        for i, a in enumerate(num_cols):
            for b in num_cols[i + 1:]:
                if np.isfinite(corr.loc[a, b]):
                    pairs.append((corr.loc[a, b], a, b))
        pairs.sort(reverse=True)
        if pairs:
            lines.append("### Most correlated feature pairs (|r|)")
            lines += [f"- `{a}` ~ `{b}`: {_fmt(r)}" for r, a, b in pairs[:6]]
            lines.append("")

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n_examples, len(df)), replace=False)
    ex = df.iloc[idx].copy()
    ex[target_name] = [classes[k] for k in y[idx]] if task == "classification" else y[idx]
    lines.append("### Example rows")
    lines.append(ex.to_csv(index=False).strip())
    return "\n".join(lines) + "\n"
