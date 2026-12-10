import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f2"] = (df["f2"] < 37.08).astype(int)
    out["c1__low_f7"] = (df["f7"] < -40.6).astype(int)
    out["c1__low_f14"] = (df["f14"] < -29.4).astype(int)
    out["c1__high_f6"] = (df["f6"] >= 19).astype(int)
    out["c1__low_f10"] = (df["f10"] < 46.5).astype(int)
    out["c1__f2_and_f14"] = ((df["f2"] < 37.1) & (df["f14"] < -29.0)).astype(int)
    out["c1__f7_and_f11"] = ((df["f7"] < -40.0) & (df["f11"] > 51.5)).astype(int)

    # c0 evidence
    out["c0__high_f2"] = (df["f2"] > 37.15).astype(int)
    out["c0__high_f7"] = (df["f7"] > -39.6).astype(int)
    out["c0__high_f14"] = (df["f14"] > -28.6).astype(int)
    out["c0__high_f8"] = (df["f8"] > 34.55).astype(int)
    out["c0__low_f3"] = (df["f3"] < -501).astype(int)
    out["c0__f2_and_f7"] = ((df["f2"] > 37.1) & (df["f7"] > -40.6)).astype(int)
    out["c0__low_f6_high_f14"] = ((df["f6"] <= 14.3) & (df["f14"] > -30)).astype(int)

    return out
