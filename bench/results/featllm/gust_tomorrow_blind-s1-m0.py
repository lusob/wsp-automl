import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 36.75).astype(int)
    out["c1__very_neg_f14"] = (df["f14"] < -32.5).astype(int)
    out["c1__neg_f13_and_f14"] = ((df["f13"] < -33.0) & (df["f14"] < -30.5)).astype(int)
    out["c1__high_f7"] = (df["f7"] > -39.0).astype(int)
    out["c1__f6_low_level"] = (df["f6"] < 13.0).astype(int)
    out["c1__high_f9"] = (df["f9"] > 46.0).astype(int)
    out["c1__low_f2_neg_f14"] = ((df["f2"] < 36.8) & (df["f14"] < -30.5)).astype(int)
    # c0 evidence
    out["c0__high_f2"] = (df["f2"] > 36.9).astype(int)
    out["c0__mild_f14"] = (df["f14"] > -30.0).astype(int)
    out["c0__low_f7"] = (df["f7"] < -39.9).astype(int)
    out["c0__mild_f13"] = (df["f13"] > -31.0).astype(int)
    out["c0__high_f2_mild_f14"] = ((df["f2"] > 36.9) & (df["f14"] > -31.0)).astype(int)
    out["c0__high_f11"] = (df["f11"] > 53.5).astype(int)
    return out
