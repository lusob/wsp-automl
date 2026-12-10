import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c1 evidence
    out["c1__f13_very_low"] = (df["f13"] < -20).astype(int)
    out["c1__f13_below_base"] = (df["f13"] < -17.2).astype(int)
    out["c1__f2_low"] = (df["f2"] < 37.3).astype(int)
    out["c1__f5_low"] = (df["f5"] < -16.4).astype(int)
    out["c1__f4_high"] = (df["f4"] > -23.0).astype(int)
    out["c1__f2_low_f13_low"] = ((df["f2"] < 37.9) & (df["f13"] < -17.2)).astype(int)
    # c0 evidence
    out["c0__f13_baseline"] = (df["f13"] >= -17.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 38.4).astype(int)
    out["c0__f5_baseline"] = (df["f5"] >= -16.0).astype(int)
    out["c0__f4_low"] = (df["f4"] < -26.5).astype(int)
    out["c0__f7_low"] = (df["f7"] < -41.0).astype(int)
    out["c0__f2_high_f13_base"] = ((df["f2"] > 38.0) & (df["f13"] >= -17.0)).astype(int)
    return out
