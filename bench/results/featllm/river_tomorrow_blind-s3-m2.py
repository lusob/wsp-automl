import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0 evidence
    out["c0__f10_very_low"] = (df["f10"] < 5).astype(int)
    out["c0__f7_very_low"] = (df["f7"] < -27.5).astype(int)
    out["c0__f6_very_low"] = (df["f6"] < -33.3).astype(int)
    out["c0__f1_low"] = (df["f1"] < 44.0).astype(int)
    out["c0__f5_very_low"] = (df["f5"] < -31.0).astype(int)
    out["c0__f3_min_f10_low"] = ((df["f3"] < -32) & (df["f10"] < 9)).astype(int)
    out["c0__f10_mid_f9_high"] = ((df["f10"] > 7.7) & (df["f10"] < 8.0) & (df["f9"] > 9.5)).astype(int)

    # c1 evidence
    out["c1__f10_max"] = (df["f10"] >= 10.1).astype(int)
    out["c1__f7_high"] = (df["f7"] > -24.0).astype(int)
    out["c1__f6_mid"] = ((df["f6"] > -33.0) & (df["f6"] < -31.5)).astype(int)
    out["c1__f1_normal"] = ((df["f1"] >= 44.05) & (df["f1"] <= 44.3)).astype(int)
    out["c1__f3_mid"] = ((df["f3"] > -31) & (df["f3"] < -24)).astype(int)
    out["c1__f5_high"] = (df["f5"] > -29.5).astype(int)
    out["c1__f10_high_f7_high"] = ((df["f10"] > 8.5) & (df["f7"] > -25)).astype(int)
    return out
