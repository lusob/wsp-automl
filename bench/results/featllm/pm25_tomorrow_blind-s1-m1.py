import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__f10_high"] = (df["f10"] > 7.8).astype(int)
    out["c1__f8_very_negative"] = (df["f8"] < -41.3).astype(int)
    out["c1__f4_high"] = (df["f4"] > 16.0).astype(int)
    out["c1__f6_less_negative"] = (df["f6"] > -32.35).astype(int)
    out["c1__f2_low"] = (df["f2"] < 48.7).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.0).astype(int)

    # Evidence for c0
    out["c0__f10_low"] = (df["f10"] < 7.3).astype(int)
    out["c0__f9_high"] = (df["f9"] > 9.5).astype(int)
    out["c0__f12_high"] = (df["f12"] > 17.5).astype(int)
    out["c0__f4_low"] = (df["f4"] < 12.5).astype(int)
    out["c0__f5_very_negative"] = (df["f5"] < -29.3).astype(int)
    out["c0__f8_less_negative"] = (df["f8"] > -40.3).astype(int)
    out["c0__f6_very_negative"] = (df["f6"] < -32.85).astype(int)

    return out
