import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__f10_high"] = (df["f10"] > 8.1).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.5).astype(int)
    out["c1__f8_low"] = (df["f8"] < -42.0).astype(int)
    out["c1__f4_high"] = (df["f4"] > 16.0).astype(int)
    out["c1__f11_low"] = (df["f11"] < 36.8).astype(int)
    out["c1__f10_f5_combo"] = ((df["f10"] > 8.0) & (df["f5"] > -29.0)).astype(int)

    # Evidence for c0
    out["c0__f10_low"] = (df["f10"] < 7.5).astype(int)
    out["c0__f5_low"] = (df["f5"] < -29.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.0).astype(int)
    out["c0__f4_low"] = (df["f4"] < 13.0).astype(int)
    out["c0__f11_high"] = (df["f11"] > 37.0).astype(int)
    out["c0__f1_low"] = (df["f1"] < 42.5).astype(int)
    out["c0__f12_extreme"] = ((df["f12"] > 20.0) | (df["f12"] < 9.0)).astype(int)

    return out
