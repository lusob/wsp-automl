import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__low_f10"] = (df["f10"] < 5).astype(int)
    out["c0__low_f4"] = (df["f4"] < 19.6).astype(int)
    out["c0__low_f1"] = (df["f1"] < 44.15).astype(int)
    out["c0__low_f7"] = (df["f7"] < -25.8).astype(int)
    out["c0__low_f5"] = (df["f5"] < -33).astype(int)
    out["c0__high_f8_low_f9"] = ((df["f8"] > -36) & (df["f9"] < 8.2)).astype(int)
    out["c0__f8_very_high"] = (df["f8"] > -35).astype(int)

    # c1 evidence
    out["c1__f10_saturated"] = (df["f10"] >= 10.0).astype(int)
    out["c1__f4_high"] = (df["f4"] >= 19.7).astype(int)
    out["c1__f1_high"] = (df["f1"] >= 44.18).astype(int)
    out["c1__f7_near_top"] = (df["f7"] > -24.8).astype(int)
    out["c1__f8_low"] = (df["f8"] < -45.7).astype(int)
    out["c1__f4_and_f1_high"] = ((df["f4"] >= 19.7) & (df["f1"] >= 44.18) & (df["f10"] > 5)).astype(int)

    return out
