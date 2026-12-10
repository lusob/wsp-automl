import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c1 evidence
    out["c1__f10_very_low"] = (df["f10"] < -5.0).astype(int)
    out["c1__f1_low"] = (df["f1"] < 40.2).astype(int)
    out["c1__f9_low"] = (df["f9"] < 8.3).astype(int)
    out["c1__f7_very_neg"] = (df["f7"] < -28.0).astype(int)
    out["c1__f6_very_neg"] = (df["f6"] < -31.15).astype(int)
    out["c1__f1_low_and_f10_neg"] = ((df["f1"] < 41.5) & (df["f10"] < -2.5)
                                     & (df["f7"] < -27.5)).astype(int)

    # c0 evidence
    out["c0__f10_high"] = (df["f10"] > -2.0).astype(int)
    out["c0__f1_high"] = (df["f1"] > 41.5).astype(int)
    out["c0__f9_high"] = (df["f9"] > 9.0).astype(int)
    out["c0__f7_less_neg"] = (df["f7"] > -27.0).astype(int)
    out["c0__f6_less_neg"] = (df["f6"] > -30.9).astype(int)
    out["c0__f10_mid_f9_high"] = ((df["f10"] > -5.0) & (df["f9"] > 8.5)).astype(int)

    return out
