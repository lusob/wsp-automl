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

    # ---- evidence for "up" (euro rises next day) ----
    out["up__high_vol"] = (vol > 0.45).astype(int)
    out["up__big_1d_move"] = (r1.abs() > 0.5).astype(int)
    out["up__strong_5d_drop_revert"] = (r5 < -1.0).astype(int)
    out["up__strong_5d_rally_momentum"] = ((r5 > 0.9) & (vol > 0.35)).astype(int)
    out["up__em_trend_continuation"] = ((em == 1) & (r20 > 1.0) & (r5 > 0)).astype(int)
    out["up__dm_high_vol_sell_off"] = ((em == 0) & (r20 < -1.0) & (vol > 0.4)).astype(int)
    out["up__midweek_high_vol"] = (wd.isin([1, 2]) & (vol > 0.4)).astype(int)

    # ---- evidence for "down" (euro falls next day) ----
    out["down__low_vol"] = (vol < 0.2).astype(int)
    out["down__calm_dm"] = ((em == 0) & (vol < 0.3)).astype(int)
    out["down__small_moves_all_horizons"] = ((r1.abs() < 0.15) & (r5.abs() < 0.5) & (vol < 0.35)).astype(int)
    out["down__monday_effect"] = ((wd == 0) & (vol < 0.45)).astype(int)
    out["down__em_moderate_vol_1d_drop"] = ((em == 1) & (r1 < -0.2) & (vol < 0.4)).astype(int)
    out["down__5d_vs_20d_reversal"] = ((r5 > 0.5) & (r20 < -0.5) & (vol < 0.45)).astype(int)
    out["down__thursday_low_mid_vol"] = ((wd == 3) & (vol < 0.35)).astype(int)
    return out
