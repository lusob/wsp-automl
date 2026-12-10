import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # Evidence for c1
    out["c1__low_f9"] = (df["f9"] < 8.4).astype(int)
    out["c1__very_low_f9"] = (df["f9"] < 7.6).astype(int)
    out["c1__low_f4"] = (df["f4"] < 12.5).astype(int)
    out["c1__low_f6"] = ((df["f6"] < -31.5) & (df["f6"] > -32.4)).astype(int)
    out["c1__high_f5"] = (df["f5"] > -29.0).astype(int)
    out["c1__low_f7"] = (df["f7"] < -29.1).astype(int)
    out["c1__low_f1_low_f9"] = ((df["f1"] < 40.0) & (df["f9"] < 8.3)).astype(int)

    # Evidence for c0
    out["c0__high_f9"] = (df["f9"] > 8.6).astype(int)
    out["c0__very_high_f9"] = (df["f9"] > 9.0).astype(int)
    out["c0__high_f4"] = (df["f4"] > 16.0).astype(int)
    out["c0__high_f10"] = (df["f10"] > -1.0).astype(int)
    out["c0__high_f1"] = (df["f1"] > 41.2).astype(int)
    out["c0__high_f7"] = (df["f7"] > -27.0).astype(int)
    out["c0__high_f6"] = (df["f6"] > -31.0).astype(int)

    return out
