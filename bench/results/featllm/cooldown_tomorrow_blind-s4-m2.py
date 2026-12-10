import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # c0: extreme / outlying values
    out["c0__f13_high"] = (df["f13"] > -26).astype(int)
    out["c0__f14_very_low"] = (df["f14"] < -19.7).astype(int)
    out["c0__f4_very_low"] = (df["f4"] < -40.85).astype(int)
    out["c0__f11_very_high"] = (df["f11"] > 58).astype(int)
    out["c0__f3_very_low"] = (df["f3"] < -506.5).astype(int)
    out["c0__f13_very_low"] = (df["f13"] < -37.7).astype(int)
    # c1: typical mid-range values
    out["c1__f13_mid"] = ((df["f13"] > -36) & (df["f13"] < -27)).astype(int)
    out["c1__f14_mid"] = ((df["f14"] > -18.5) & (df["f14"] < -10)).astype(int)
    out["c1__f4_mid"] = ((df["f4"] > -39) & (df["f4"] < -30)).astype(int)
    out["c1__f11_mid"] = ((df["f11"] > 47) & (df["f11"] < 57)).astype(int)
    out["c1__f3_mid"] = ((df["f3"] > -504) & (df["f3"] < -494)).astype(int)
    out["c1__f12_mid"] = ((df["f12"] > -11) & (df["f12"] < -5)).astype(int)
    return out
