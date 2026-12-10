import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__f10_high"] = (df["f10"] >= 8.15).astype(int)
    out["c1__f4_high"] = (df["f4"] >= 16.5).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.6).astype(int)
    out["c1__f8_low"] = (df["f8"] < -41.0).astype(int)
    out["c1__f4_f10_both_high"] = ((df["f4"] >= 16.0) & (df["f10"] >= 8.1)).astype(int)
    out["c1__f6_high"] = (df["f6"] > -32.3).astype(int)

    # Evidence for c0
    out["c0__f10_low"] = (df["f10"] < 7.7).astype(int)
    out["c0__f4_low"] = (df["f4"] < 15.7).astype(int)
    out["c0__f5_low"] = (df["f5"] < -28.9).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.0).astype(int)
    out["c0__f6_low"] = (df["f6"] < -32.75).astype(int)
    out["c0__f11_high_f10_mid"] = ((df["f11"] > 38.0) & (df["f10"] < 8.1)).astype(int)

    return out
