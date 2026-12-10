import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__f10_high"] = (df["f10"] > 8.1).astype(int)
    out["c1__f4_high"] = (df["f4"] > 16.0).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.7).astype(int)
    out["c1__f8_low"] = (df["f8"] < -41.5).astype(int)
    out["c1__f11_base"] = (df["f11"] < 37.0).astype(int)
    out["c1__f4_f10_combo"] = ((df["f4"] > 15.5) & (df["f10"] > 7.5)).astype(int)

    # Evidence for c0
    out["c0__f10_low"] = (df["f10"] < 7.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 14.5).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.9).astype(int)
    out["c0__f11_high"] = (df["f11"] > 37.3).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.0).astype(int)
    out["c0__f12_extreme"] = ((df["f12"] > 20) | (df["f12"] < 9)).astype(int)
    out["c0__f10_neg"] = (df["f10"] < 2.0).astype(int)

    return out
