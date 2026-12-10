import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    f1, f2, f3, f4, f5 = df["f1"], df["f2"], df["f3"], df["f4"], df["f5"]
    f6, f7, f8, f9, f10 = df["f6"], df["f7"], df["f8"], df["f9"], df["f10"]

    # c0 evidence
    out["c0__f3_mid_25"] = ((f3 > -27) & (f3 < -24)).astype(int)
    out["c0__f5_lowish"] = ((f5 < -29.5) & (f5 > -32.5)).astype(int)
    out["c0__f7_mid"] = ((f7 < -24.9) & (f7 > -26.3)).astype(int)
    out["c0__f10_negative_f2_normal"] = ((f10 < 0) & (f2 < 46)).astype(int)
    out["c0__f3_mid_and_f5_low"] = ((f3 > -27) & (f3 < -24) & (f5 < -28.1)).astype(int)
    out["c0__f4_low_f5_low"] = ((f4 < 18.5) & (f5 < -30) & (f2 < 47)).astype(int)

    # c1 evidence
    out["c1__f5_high"] = (f5 > -29).astype(int)
    out["c1__f3_very_low"] = (f3 <= -28).astype(int)
    out["c1__f7_high"] = (f7 > -23.7).astype(int)
    out["c1__f8_very_low"] = (f8 < -46.5).astype(int)
    out["c1__f3_top"] = (f3 > -24).astype(int)
    out["c1__f2_extreme"] = (f2 > 47).astype(int)
    out["c1__f3_low_f5_high"] = ((f3 <= -28) & (f5 > -29.5)).astype(int)
    return out
