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

    # Evidence for 'up': short-term mean reversion after the euro fell
    out["up__big_1d_drop"] = (r1 < -0.2).astype(int)
    out["up__1d_drop_vs_vol"] = ((r1 < 0) & (vol > 0) & (r1.abs() > 0.6 * vol)).astype(int)
    out["up__friday"] = (wd == 4).astype(int)
    out["up__em_large_20d_drop"] = ((em == 1) & (r20 < -1.0) & (r1 < 0)).astype(int)
    out["up__1d_drop_5d_up"] = ((r1 < -0.1) & (r5 > 0)).astype(int)
    out["up__thursday_dip"] = ((wd == 3) & (r1 <= 0.02)).astype(int)

    # Evidence for 'down': mean reversion after the euro rose
    out["down__1d_rise"] = (r1 > 0.05).astype(int)
    out["down__big_5d_rally"] = (r5 > 1.0).astype(int)
    out["down__wednesday"] = (wd == 2).astype(int)
    out["down__1d_rise_vs_vol"] = ((r1 > 0) & (vol > 0) & (r1 > 0.3 * vol)).astype(int)
    out["down__pegged_nonfriday"] = ((vol < 0.01) & (wd != 4)).astype(int)
    out["down__small_drift_low_vol_dm"] = ((em == 0) & (r1.abs() < 0.1) & (r5 < 0) & (wd != 4)).astype(int)

    return out
