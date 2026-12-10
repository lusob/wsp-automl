import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__low_f4"] = (df["f4"] < 19.7).astype(int)
    out["c0__low_f1"] = (df["f1"] < 44.14).astype(int)
    out["c0__neg_or_low_f10"] = (df["f10"] < 4.5).astype(int)
    out["c0__very_low_f5"] = (df["f5"] < -33).astype(int)
    out["c0__f3_mid"] = (np.isclose(df["f3"], -25.57, atol=0.05)).astype(int)
    out["c0__high_f8"] = (df["f8"] > -36).astype(int)
    out["c0__low_f7"] = (df["f7"] < -25.0).astype(int)

    # c1 evidence
    out["c1__f4_normal"] = ((df["f4"] >= 19.7) & (df["f4"] < 22)).astype(int)
    out["c1__f1_high"] = (df["f1"] >= 44.14).astype(int)
    out["c1__f10_high"] = (df["f10"] > 5).astype(int)
    out["c1__f8_low"] = (df["f8"] < -42).astype(int)
    out["c1__f3_not_mid"] = (~np.isclose(df["f3"], -25.57, atol=0.05) & df["f3"].notna()).astype(int)
    out["c1__f7_high"] = (df["f7"] > -25.0).astype(int)
    out["c1__f5_normal"] = (df["f5"] > -33).astype(int)

    return out
