import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 rules: c0 rows all have high (less negative) f8, high f5
    out["c0__f8_high"] = (df["f8"] > -5.0).astype(int)
    out["c0__f8_high_f5_high"] = ((df["f8"] > -4.95) & (df["f5"] > 18)).astype(int)
    out["c0__f1_large_f5_high"] = ((df["f1"] > 15) & (df["f5"] > 15)).astype(int)
    out["c0__low_f3_high_f8"] = ((df["f3"] < 61) & (df["f8"] > -5.0)).astype(int)
    out["c0__low_f6_high_f8"] = ((df["f6"] < 23.6) & (df["f8"] > -5.0) & (df["f7"] < -31)).astype(int)
    out["c0__f4_low_f8_high"] = ((df["f4"] < -41.5) & (df["f8"] > -5.0)).astype(int)

    # c1 rules
    out["c1__f8_low"] = (df["f8"] < -5.5).astype(int)
    out["c1__f8_very_low"] = (df["f8"] < -7.0).astype(int)
    out["c1__f5_low"] = (df["f5"] < 15).astype(int)
    out["c1__f4_high"] = (df["f4"] > -41).astype(int)
    out["c1__f6_high_f1_moderate"] = ((df["f6"] > 25) & (df["f1"] < 15)).astype(int)
    out["c1__f2_low_f3_high_f1_small"] = ((df["f2"] < 16.8) & (df["f3"] > 66) & (df["f1"] < 14)).astype(int)
    return out
