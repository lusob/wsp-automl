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

    # ---- UP: euro likely to rise next day (mean reversion after euro weakness) ----
    out["up__neg_20d"] = (r20 < -0.1).astype(int)
    out["up__strong_neg_20d"] = (r20 < -1.0).astype(int)
    out["up__neg_5d_and_20d"] = ((r5 < -0.1) & (r20 < -0.1)).astype(int)
    out["up__pegged_low_vol"] = (vol < 0.02).astype(int)
    out["up__em_big_20d_drop"] = ((em == 1) & (r20 < -1.5)).astype(int)
    out["up__midweek_neg_20d"] = (wd.isin([1, 2]) & (r20 < 0)).astype(int)

    # ---- DOWN: euro likely to fall next day (mean reversion after euro strength) ----
    out["down__pos_20d"] = ((r20 > 0.03) & (vol >= 0.02)).astype(int)
    out["down__strong_pos_20d"] = (r20 > 0.6).astype(int)
    out["down__pos_5d_and_20d"] = ((r5 > 0.1) & (r20 > 0.1)).astype(int)
    out["down__em_pos_20d"] = ((em == 1) & (r20 > 0)).astype(int)
    out["down__friday_em"] = ((wd == 4) & (em == 1)).astype(int)
    out["down__monday_em_nonneg_20d"] = ((wd == 0) & (em == 1) & (r20 > -1.0)).astype(int)
    out["down__big_1d_drop_pos_20d"] = ((r1 < -0.3) & (r20 > 0)).astype(int)

    return out
