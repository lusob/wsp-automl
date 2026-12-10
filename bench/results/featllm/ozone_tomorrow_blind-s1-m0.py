import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -3.4).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.6).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.6).astype(int)
    out["c1__f7_very_neg"] = (df["f7"] < -29.5).astype(int)
    out["c1__f6_very_neg"] = (df["f6"] < -31.8).astype(int)
    out["c1__f1_f9_combo"] = ((df["f1"] < 41.0) & (df["f9"] < 8.7)).astype(int)

    # c0 evidence
    out["c0__f10_nonneg"] = (df["f10"] > -1.0).astype(int)
    out["c0__f9_high"] = (df["f9"] > 8.75).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.0).astype(int)
    out["c0__f7_less_neg"] = (df["f7"] > -27.0).astype(int)
    out["c0__f6_high"] = (df["f6"] > -31.2).astype(int)
    out["c0__f2_high"] = (df["f2"] > 49.6).astype(int)
    out["c0__f1_f9_combo"] = ((df["f1"] > 40.65) & (df["f9"] > 8.64)).astype(int)

    return out
