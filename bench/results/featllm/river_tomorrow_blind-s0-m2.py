import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 rules
    out["c0__f8_near_41p7"] = ((df["f8"] > -42.5) & (df["f8"] < -41.0)).astype(int)
    out["c0__f9_mid_band"] = ((df["f9"] >= 9.6) & (df["f9"] <= 9.83)).astype(int)
    out["c0__f6_high"] = (df["f6"] > -31.75).astype(int)
    out["c0__f8_mid_range"] = ((df["f8"] > -46.0) & (df["f8"] < -38.0)).astype(int)
    out["c0__f4_low_f10_max"] = ((df["f4"] < 19.8) & (df["f10"] >= 10.1)).astype(int)
    out["c0__f5_flat_f8_mid"] = ((df["f5"] >= -28.0) & (df["f8"] > -42.5) & (df["f8"] < -35.0)).astype(int)

    # c1 rules
    out["c1__f9_low"] = (df["f9"] < 9.3).astype(int)
    out["c1__f8_very_low"] = (df["f8"] < -46.5).astype(int)
    out["c1__f6_low"] = (df["f6"] < -32.2).astype(int)
    out["c1__f2_elevated"] = ((df["f2"] > 44.92) & (df["f3"] > -32.0)).astype(int)
    out["c1__f4_high"] = (df["f4"] > 20.0).astype(int)
    out["c1__f10_reduced"] = ((df["f10"] < 9.0) & (df["f4"] > 19.0)).astype(int)
    out["c1__f9_max_f8_low"] = ((df["f9"] >= 9.85) & (df["f8"] < -43.0) & (df["f4"] > 19.6)).astype(int)

    return out
