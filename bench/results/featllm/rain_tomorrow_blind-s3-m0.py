import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f13_low"] = (df["f13"] < -20.0).astype(int)
    out["c1__f5_very_low"] = (df["f5"] < -17.0).astype(int)
    out["c1__f3_very_low"] = (df["f3"] < -28.0).astype(int)
    out["c1__f2_low"] = (df["f2"] < 36.9).astype(int)
    out["c1__f2_low_and_f13_low"] = ((df["f2"] < 37.3) & (df["f13"] < -19.0)).astype(int)
    out["c1__f7_high"] = (df["f7"] > -38.5).astype(int)
    out["c1__f12_high"] = (df["f12"] > -1.0).astype(int)

    # c0 evidence
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f2_high"] = (df["f2"] > 38.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] > -16.05).astype(int)
    out["c0__f7_low"] = (df["f7"] < -40.5).astype(int)
    out["c0__f3_mid"] = ((df["f3"] > -26.5) & (df["f3"] < -21.0)).astype(int)
    out["c0__f2_high_f13_base"] = ((df["f2"] > 37.2) & (df["f13"] > -18.0)).astype(int)
    out["c0__f4_low"] = (df["f4"] < -25.5).astype(int)

    return out
