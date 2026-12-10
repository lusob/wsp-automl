import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # c0 evidence
    out["c0__f3_high_minus25"] = (df["f3"] > -27).astype(int)
    out["c0__f5_low"] = (df["f5"] < -29.9).astype(int)
    out["c0__f7_low"] = (df["f7"] < -24.9).astype(int)
    out["c0__f6_lowish_f5_low"] = ((df["f6"] < -32.5) & (df["f5"] < -29.5)).astype(int)
    out["c0__f3hi_f9_low"] = ((df["f3"] > -27) & (df["f9"] < 7.5)).astype(int)
    out["c0__f3hi_f8_mid"] = ((df["f3"] > -27) & (df["f8"] < -41.5) & (df["f8"] > -47)).astype(int)
    out["c0__f10_negative_f7_low"] = ((df["f10"] < 0) & (df["f7"] < -25)).astype(int)

    # c1 evidence
    out["c1__f5_near_baseline"] = (df["f5"] > -28.7).astype(int)
    out["c1__f7_baseline"] = (df["f7"] > -23.7).astype(int)
    out["c1__f3_very_low"] = (df["f3"] < -29).astype(int)
    out["c1__f8_extreme"] = ((df["f8"] > -40) | (df["f8"] < -47.5)).astype(int)
    out["c1__f4_high"] = (df["f4"] > 19.8).astype(int)
    out["c1__f10_mid"] = ((df["f10"] > 0) & (df["f10"] < 9.7)).astype(int)
    out["c1__f2_baseline_f3_low"] = ((df["f2"] < 44.95) & (df["f3"] < -29)).astype(int)

    return out
