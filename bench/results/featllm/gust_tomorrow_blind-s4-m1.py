import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f14_low"] = (df["f14"] < -30).astype(int)
    out["c1__f14_mid_low"] = ((df["f14"] < -30) & (df["f14"] > -35)).astype(int)
    out["c1__f2_below_37"] = (df["f2"] < 37.0).astype(int)
    out["c1__f10_near_45_5"] = ((df["f10"] - 45.52).abs() < 0.1).astype(int)
    out["c1__f12_mid"] = ((df["f12"] < -8.5) & (df["f12"] > -11.6)).astype(int)
    out["c1__f8_lowmid_f14_low"] = ((df["f8"] < 34.3) & (df["f14"] < -30)).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 51.5) & (df["f11"] < 53.5)).astype(int)

    # c0 evidence
    out["c0__f14_high"] = (df["f14"] > -30).astype(int)
    out["c0__f2_above_37"] = (df["f2"] > 37.0).astype(int)
    out["c0__f14_very_high"] = (df["f14"] > -27).astype(int)
    out["c0__f12_extreme"] = ((df["f12"] > -8.0) | (df["f12"] < -11.6)).astype(int)
    out["c0__f11_high"] = (df["f11"] > 53.6).astype(int)
    out["c0__f1_high_f2_high"] = ((df["f1"] > 11) & (df["f2"] > 36.2)).astype(int)
    out["c0__f10_not_45"] = ((df["f10"] - 45.52).abs() >= 0.1).astype(int)

    return out
