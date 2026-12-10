import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f10_negative"] = (df["f10"] < 0).astype(int)
    out["c0__f1_low"] = (df["f1"] < 44.0).astype(int)
    out["c0__f4_low"] = (df["f4"] < 19.6).astype(int)
    out["c0__f7_very_low"] = (df["f7"] < -25.9).astype(int)
    out["c0__f5_very_low"] = (df["f5"] < -33).astype(int)
    out["c0__f8_high_f9_max"] = ((df["f8"] > -36) & (df["f9"] > 9.85)).astype(int)
    out["c0__f3_mid_f4_low"] = ((df["f3"] == -25.57) & (df["f4"] < 19.7)).astype(int)
    # c1 evidence
    out["c1__f10_high"] = (df["f10"] > 9.9).astype(int)
    out["c1__f3_high"] = (df["f3"] > -24).astype(int)
    out["c1__f4_high"] = (df["f4"] > 19.7).astype(int)
    out["c1__f7_near_max"] = (df["f7"] > -24).astype(int)
    out["c1__f8_low"] = (df["f8"] < -45.7).astype(int)
    out["c1__f1_normal"] = ((df["f1"] >= 44.14) & (df["f1"] <= 44.4)).astype(int)
    out["c1__f10_pos_f5_normal"] = ((df["f10"] > 0) & (df["f5"] > -33)).astype(int)
    return out
