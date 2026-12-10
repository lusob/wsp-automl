import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f1"] = (df["f1"] < 3.5).astype(int)
    out["c1__low_f13"] = (df["f13"] < -17.7).astype(int)
    out["c1__low_f5"] = (df["f5"] < -16.05).astype(int)
    out["c1__high_f10"] = (df["f10"] > 52.5).astype(int)
    out["c1__high_f12"] = (df["f12"] > -4.5).astype(int)
    out["c1__low_f2"] = (df["f2"] < 36.9).astype(int)
    out["c1__lowf1_lowf13"] = ((df["f1"] < 4.5) & (df["f13"] < -17.2)).astype(int)
    # c0 evidence
    out["c0__high_f1"] = (df["f1"] > 5.0).astype(int)
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] >= -16.0).astype(int)
    out["c0__low_f10"] = (df["f10"] < 48.5).astype(int)
    out["c0__low_f12"] = (df["f12"] < -5.3).astype(int)
    out["c0__highf1_f13base"] = ((df["f1"] > 4.5) & (df["f13"] > -17.5)).astype(int)
    return out
