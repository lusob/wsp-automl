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

    # Evidence for "up": short-term mean reversion after EUR weakness
    out["up__big_1d_drop"] = (r1 < -0.2).astype(int)
    out["up__1d_drop_scaled_by_vol"] = ((r1 < 0) & (vol > 0) & ((r1 / vol) < -0.5)).astype(int)
    out["up__friday"] = (wd == 4).astype(int)
    out["up__em_1d_drop"] = ((em == 1) & (r1 < -0.05)).astype(int)
    out["up__high_vol_drop"] = ((vol > 0.4) & (r1 < -0.15)).astype(int)
    out["up__5d_neg_1d_neg"] = ((r5 < -0.5) & (r1 < -0.1) & (r20 > -5)).astype(int)

    # Evidence for "down": reversal after EUR strength, midweek drift
    out["down__1d_gain"] = (r1 > 0.05).astype(int)
    out["down__big_5d_gain"] = (r5 > 1.0).astype(int)
    out["down__1d_gain_scaled_by_vol"] = ((r1 > 0) & (vol > 0) & ((r1 / vol) > 0.3)).astype(int)
    out["down__wednesday"] = (wd == 2).astype(int)
    out["down__small_moves_low_vol_nonEM"] = ((em == 0) & (r1.abs() < 0.08) & (r5 < -0.05)).astype(int)
    out["down__extended_20d_trend"] = ((r20 < -5) & (r1 > -0.4)).astype(int)
    return out
