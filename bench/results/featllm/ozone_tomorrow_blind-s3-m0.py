import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__low_f9"] = (df["f9"] < 8.4).astype(int)
    out["c1__very_low_f9"] = (df["f9"] < 7.9).astype(int)
    out["c1__low_f4"] = (df["f4"] < 14.7).astype(int)
    out["c1__low_f6"] = (df["f6"] < -31.5).astype(int)
    out["c1__high_f5"] = (df["f5"] > -29.5).astype(int)
    out["c1__low_f10_low_f9"] = ((df["f10"] < -5) & (df["f9"] < 8.4)).astype(int)
    out["c1__low_f4_low_f9"] = ((df["f4"] < 14.7) & (df["f9"] < 8.6)).astype(int)

    # c0 evidence
    out["c0__high_f9"] = (df["f9"] > 8.6).astype(int)
    out["c0__high_f4"] = (df["f4"] > 15.0).astype(int)
    out["c0__high_f10"] = (df["f10"] > -1.0).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.4).astype(int)
    out["c0__high_f7"] = (df["f7"] > -27.3).astype(int)
    out["c0__high_f9_high_f4"] = ((df["f9"] > 8.4) & (df["f4"] > 15.0)).astype(int)

    return out
