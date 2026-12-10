import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__low_f10"] = (df["f10"] < -3.5).astype(int)
    out["c1__low_f1"] = (df["f1"] < 40.5).astype(int)
    out["c1__low_f9"] = (df["f9"] < 8.4).astype(int)
    out["c1__high_f8"] = (df["f8"] > -37.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.0).astype(int)
    out["c1__low_f10_and_f1"] = ((df["f10"] < -4.0) & (df["f1"] < 40.9)).astype(int)
    out["c1__very_low_f6"] = (df["f6"] < -31.9).astype(int)

    # Evidence for c0
    out["c0__high_f10"] = (df["f10"] > -1.0).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.4).astype(int)
    out["c0__high_f9"] = (df["f9"] > 8.75).astype(int)
    out["c0__low_f8"] = (df["f8"] < -40.3).astype(int)
    out["c0__low_f3"] = (df["f3"] < -31.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 49.5).astype(int)
    out["c0__high_f7"] = (df["f7"] > -26.0).astype(int)

    return out
