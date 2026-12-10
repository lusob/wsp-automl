import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 7.8).astype(int)
    out["c1__f8_low"] = (df["f8"] < -43.4).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.65).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f6_high"] = (df["f6"] > -32.6).astype(int)
    out["c1__f4_high_f10_high"] = ((df["f4"] > 15.0) & (df["f10"] > 7.5)).astype(int)

    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.3).astype(int)
    out["c0__f10_negative"] = (df["f10"] < 2.0).astype(int)
    out["c0__f5_low"] = (df["f5"] < -29.4).astype(int)
    out["c0__f9_high"] = (df["f9"] > 9.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 12.0).astype(int)
    out["c0__f8_high"] = (df["f8"] > -41.0).astype(int)
    out["c0__f6_low"] = (df["f6"] < -32.85).astype(int)

    return out
