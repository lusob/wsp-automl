import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f4, f5, f6, f8, f9, f10, f12 = (df[c] for c in ["f1", "f4", "f5", "f6", "f8", "f9", "f10", "f12"])

    # c0 evidence
    out["c0__low_f4"] = (f4 < 15.6).astype(int)
    out["c0__low_f10"] = (f10 < 7.5).astype(int)
    out["c0__low_f5"] = (f5 < -29.0).astype(int)
    out["c0__low_f1"] = (f1 < 43.6).astype(int)
    out["c0__high_f8"] = (f8 > -40.0).astype(int)
    out["c0__low_f6"] = (f6 < -32.9).astype(int)
    out["c0__high_f12_low_f10"] = ((f12 > 17.0) & (f10 < 8.0)).astype(int)

    # c1 evidence
    out["c1__high_f4"] = (f4 > 16.5).astype(int)
    out["c1__high_f10"] = (f10 > 8.4).astype(int)
    out["c1__high_f5"] = (f5 > -28.6).astype(int)
    out["c1__low_f8"] = (f8 < -41.0).astype(int)
    out["c1__high_f4_f1_ok"] = ((f4 > 16.0) & (f1 >= 43.6)).astype(int)
    out["c1__low_f9_high_f10"] = ((f9 < 8.3) & (f10 > 8.0)).astype(int)
    out["c1__high_f6"] = (f6 > -32.0).astype(int)

    return out
