import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f10_low"] = (df["f10"] < 7.5).astype(int)
    out["c0__f10_negative"] = (df["f10"] < 2).astype(int)
    out["c0__f9_high"] = (df["f9"] > 9.5).astype(int)
    out["c0__f5_very_low"] = (df["f5"] < -29.5).astype(int)
    out["c0__f8_high"] = (df["f8"] > -40.5).astype(int)
    out["c0__f12_high"] = (df["f12"] > 17.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 12.5).astype(int)

    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 7.75).astype(int)
    out["c1__f8_low"] = (df["f8"] < -43.0).astype(int)
    out["c1__f5_high"] = (df["f5"] > -28.8).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f4_high"] = (df["f4"] > 18.0).astype(int)
    out["c1__f6_high"] = (df["f6"] > -32.3).astype(int)
    out["c1__f10_hi_f9_lo"] = ((df["f10"] > 8.0) & (df["f9"] < 9.0)).astype(int)

    return out
