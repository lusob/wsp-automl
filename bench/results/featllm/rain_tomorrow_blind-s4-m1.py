import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f13"] = (df["f13"] < -20.3).astype(int)
    out["c1__low_f5"] = (df["f5"] < -16.4).astype(int)
    out["c1__low_f2"] = (df["f2"] < 37.5).astype(int)
    out["c1__high_f4"] = (df["f4"] > -22.0).astype(int)
    out["c1__low_f9"] = (df["f9"] < 459.6).astype(int)
    out["c1__f5_f13_combo"] = ((df["f5"] < -16.3) & (df["f13"] < -17.5)).astype(int)
    out["c1__low_f2_high_f4"] = ((df["f2"] < 37.9) & (df["f4"] > -24.0)).astype(int)

    # c0 evidence
    out["c0__f13_baseline"] = (df["f13"] > -17.0).astype(int)
    out["c0__f5_baseline"] = (df["f5"] > -16.05).astype(int)
    out["c0__high_f2"] = (df["f2"] > 38.2).astype(int)
    out["c0__low_f4"] = (df["f4"] < -26.5).astype(int)
    out["c0__high_f11"] = (df["f11"] > 55.5).astype(int)
    out["c0__low_f7"] = (df["f7"] < -40.9).astype(int)
    out["c0__high_f9"] = (df["f9"] > 462.0).astype(int)

    return out
