import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # Evidence for c1
    out["c1__high_f4"] = (df["f4"] > 16.0).astype(int)
    out["c1__high_f10"] = (df["f10"] > 8.4).astype(int)
    out["c1__low_f8"] = (df["f8"] < -41.0).astype(int)
    out["c1__low_f2"] = (df["f2"] < 48.5).astype(int)
    out["c1__high_f5"] = (df["f5"] > -28.6).astype(int)
    out["c1__f4_high_and_f1_normal"] = ((df["f4"] > 16.0) & (df["f1"] >= 43.6)).astype(int)
    # Evidence for c0
    out["c0__low_f4"] = (df["f4"] < 15.2).astype(int)
    out["c0__low_f10"] = (df["f10"] < 7.5).astype(int)
    out["c0__high_f8"] = (df["f8"] > -40.0).astype(int)
    out["c0__high_f2"] = (df["f2"] > 50.0).astype(int)
    out["c0__low_f5"] = (df["f5"] < -29.0).astype(int)
    out["c0__low_f1"] = (df["f1"] < 43.6).astype(int)
    out["c0__low_f12"] = (df["f12"] < 9.3).astype(int)
    return out
