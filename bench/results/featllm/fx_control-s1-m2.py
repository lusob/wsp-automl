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

    # ---- UP: euro rises against the currency next business day ----
    # Strong one-day move with high volatility tends to continue (momentum / trend in stress)
    out["up__big_1d_jump"] = (r1 > 0.5).astype(int)
    # High-volatility regime: euro strengthening episodes persist
    out["up__high_vol"] = (vol > 0.5).astype(int)
    # Strong 20-day euro uptrend against EM currency (EM sell-off continuation)
    out["up__em_strong_20d_trend"] = ((em == 1) & (r20 > 3.0)).astype(int)
    # Developed-market currencies: modest positive daily move tends to continue
    out["up__dm_pos_1d_momentum"] = ((em == 0) & (r1 > 0.05) & (r1 < 0.5) & (r5 > -0.2)).astype(int)
    # Midweek (Wednesday) tends to show euro gains in sample
    out["up__wednesday"] = (wd == 2).astype(int)
    # Developed currency: small dip after a longer euro rise -> bounce back up
    out["up__dm_small_dip_in_uptrend"] = ((em == 0) & (r1 < 0) & (r1 > -0.15) & (r20 > -2.0) & (r5 > -1.5) & ((r20 > 0.5) | (r5 > 0))).astype(int)
    # Very low volatility (pegged / quiet currency): flat-to-up drift
    out["up__very_low_vol"] = (vol < 0.12).astype(int) & (r1 >= -0.15).astype(int)

    # ---- DOWN: euro falls against the currency next business day ----
    # EM currency: moderate euro gain on the day tends to mean-revert
    out["down__em_moderate_1d_gain_revert"] = ((em == 1) & (r1 > 0.1) & (r1 < 0.5)).astype(int)
    # Friday: euro weakness into the following Monday in sample
    out["down__friday"] = (wd == 4).astype(int)
    # EM currency where euro has been falling over the week: continuation
    out["down__em_neg_5d"] = ((em == 1) & (r5 < -0.4)).astype(int)
    # Large one-day euro drop tends to continue
    out["down__big_1d_drop"] = (r1 < -0.25).astype(int)
    # Euro in 20-day downtrend with negative day: trend continuation
    out["down__neg_20d_and_neg_1d"] = ((r20 < -1.0) & (r1 < -0.02) & (vol < 0.5)).astype(int)
    # EM currency with euro having overshot on the week after a big 5d rise -> reversal
    out["down__em_5d_overshoot"] = ((em == 1) & (r5 > 0.5) & (r1 < 0.5)).astype(int)
    # Developed: euro up modestly over a month but falling today -> continued pullback
    out["down__dm_pullback"] = ((em == 0) & (r1 < -0.15) & (vol < 0.3)).astype(int)

    return out
