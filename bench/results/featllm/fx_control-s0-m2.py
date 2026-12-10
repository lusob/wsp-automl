import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    r1 = df["ret_1d_pct"]
    r5 = df["ret_5d_pct"]
    r20 = df["ret_20d_pct"]
    vol = df["vol_20d_pct"]
    wd = df["weekday_mon0"]
    em = df["emerging_market"]

    # ---- up: evidence the euro rises next day ----
    out["up__strong_positive_momentum"] = ((r5 > 1.0) & (r20 > 1.0)).fillna(False).astype(int)
    out["up__mean_revert_after_20d_drop"] = ((r20 < -1.5) & (r1 > -0.4)).fillna(False).astype(int)
    out["up__positive_1d_high_vol"] = ((r1 > 0.1) & (vol > 0.2)).fillna(False).astype(int)
    out["up__em_mild_dip_reversal"] = ((em == 1) & (r1 < -0.05) & (r20 < 0.5) & (r20 > -1.0)).fillna(False).astype(int)
    out["up__midweek_dip"] = ((wd == 2) & (r1 < 0) & (r5 < -0.3)).fillna(False).astype(int)
    out["up__em_positive_5d"] = ((em == 1) & (r5 > 0.5)).fillna(False).astype(int)

    # ---- down: evidence the euro falls next day ----
    out["down__near_zero_vol_peg"] = (vol < 0.05).fillna(False).astype(int)
    out["down__low_vol_flat"] = ((vol < 0.18) & (r20.abs() < 0.5)).fillna(False).astype(int)
    out["down__large_1d_drop"] = (r1 < -0.45).fillna(False).astype(int)
    out["down__em_strong_20d_up_reversal"] = ((em == 1) & (r20 > 0.9) & (r5 < 0)).fillna(False).astype(int)
    out["down__em_falling_momentum"] = ((em == 1) & (r5 < -0.6) & (r1 < -0.15) & (r20 < 1.5)).fillna(False).astype(int)
    out["down__friday_negative_5d"] = ((wd == 4) & (r5 < -0.5)).fillna(False).astype(int)
    out["down__5d_surge_20d_lag"] = ((r5 > 1.0) & (r20 < r5) & (em == 0) & (r1 < 0)).fillna(False).astype(int)

    return out
