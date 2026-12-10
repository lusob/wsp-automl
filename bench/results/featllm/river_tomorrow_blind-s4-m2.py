import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__low_f1"] = (df["f1"] < 44.16).astype(int)
    out["c0__low_f4"] = (df["f4"] < 19.5).astype(int)
    out["c0__neg_f7"] = (df["f7"] < -24.3).astype(int)
    out["c0__neg_f5"] = (df["f5"] < -28.9).astype(int)
    out["c0__f9_saturated"] = (df["f9"] > 9.8).astype(int)
    out["c0__low_f1_low_f4"] = ((df["f1"] < 44.16) & (df["f4"] < 19.8)).astype(int)
    out["c0__f2_low_f4_low"] = ((df["f2"] < 44.95) & (df["f4"] < 19.0)).astype(int)

    # c1 evidence
    out["c1__high_f1"] = (df["f1"] >= 44.18).astype(int)
    out["c1__high_f4"] = (df["f4"] >= 19.8).astype(int)
    out["c1__mild_f7"] = (df["f7"] > -23.7).astype(int)
    out["c1__f9_below_max"] = (df["f9"] < 9.5).astype(int)
    out["c1__mild_f5"] = (df["f5"] > -28.4).astype(int)
    out["c1__high_f1_mild_f7"] = ((df["f1"] >= 44.18) & (df["f7"] > -24.2)).astype(int)
    out["c1__f8_low"] = (df["f8"] < -45.0).astype(int)

    return out
