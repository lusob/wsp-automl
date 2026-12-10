import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f1"] = (df["f1"] < 4.1).astype(int)
    out["c1__low_f13"] = (df["f13"] < -19.5).astype(int)
    out["c1__f5_below_floor"] = (df["f5"] < -16.25).astype(int)
    out["c1__high_f12"] = (df["f12"] > -4.5).astype(int)
    out["c1__high_f10"] = (df["f10"] >= 53.9).astype(int)
    out["c1__low_f2"] = (df["f2"] < 36.9).astype(int)
    out["c1__low_f1_and_low_f13"] = ((df["f1"] < 4.5) & (df["f13"] < -17.2)).astype(int)

    # c0 evidence
    out["c0__f5_at_floor"] = (df["f5"] <= -15.985).astype(int)
    out["c0__f13_at_ceiling"] = (df["f13"] >= -16.95).astype(int)
    out["c0__high_f1"] = (df["f1"] > 8.0).astype(int)
    out["c0__low_f12"] = (df["f12"] < -5.3).astype(int)
    out["c0__low_f10"] = (df["f10"] < 48.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 37.9).astype(int)
    out["c0__f1_mid_f13_high"] = ((df["f1"] > 4.5) & (df["f13"] > -17.5)).astype(int)

    return out
