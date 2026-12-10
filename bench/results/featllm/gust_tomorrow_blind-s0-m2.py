import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__f1_mid_range"] = ((df["f1"] >= 5.5) & (df["f1"] <= 9.0)).astype(int)
    out["c1__f12_low"] = (df["f12"] < -8.6).astype(int)
    out["c1__f14_low"] = (df["f14"] < -28.0).astype(int)
    out["c1__f13_low"] = (df["f13"] < -33.5).astype(int)
    out["c1__f5_below_16"] = (df["f5"] < -16.05).astype(int)
    out["c1__f12_f14_low"] = ((df["f12"] < -9.0) & (df["f14"] < -29.0)).astype(int)

    # Evidence for c0
    out["c0__f1_small"] = (df["f1"] < 4.5).astype(int)
    out["c0__f12_high"] = (df["f12"] > -7.0).astype(int)
    out["c0__f14_high"] = (df["f14"] > -26.0).astype(int)
    out["c0__f13_high"] = (df["f13"] > -30.0).astype(int)
    out["c0__f1_very_high"] = (df["f1"] > 15.0).astype(int)
    out["c0__f5_near_16"] = (df["f5"] >= -16.02).astype(int)

    return out
