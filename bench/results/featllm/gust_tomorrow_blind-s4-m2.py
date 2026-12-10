import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f14_low"] = (df["f14"] < -30).astype(int)
    out["c1__f2_below_37"] = (df["f2"] < 37.0).astype(int)
    out["c1__f12_mid_low"] = ((df["f12"] < -8.0) & (df["f12"] > -12.0)).astype(int)
    out["c1__f10_45_5"] = ((df["f10"] > 45.0) & (df["f10"] < 46.0)).astype(int)
    out["c1__f14_mid_band"] = ((df["f14"] < -30) & (df["f14"] > -42)).astype(int)
    out["c1__f8_mid"] = ((df["f8"] > 33.6) & (df["f8"] < 34.6)).astype(int)
    out["c1__f13_low_f2_low"] = ((df["f13"] < -32) & (df["f2"] < 37.0)).astype(int)

    # c0 evidence
    out["c0__f14_high"] = (df["f14"] > -30).astype(int)
    out["c0__f2_above_37"] = (df["f2"] >= 37.0).astype(int)
    out["c0__f1_high"] = (df["f1"] > 10.5).astype(int)
    out["c0__f11_high"] = (df["f11"] > 53.5).astype(int)
    out["c0__f14_extreme"] = (df["f14"] < -42).astype(int)
    out["c0__f10_low_43_44"] = (df["f10"] < 44.5).astype(int)
    out["c0__f12_mild"] = (df["f12"] > -7.0).astype(int)

    return out
