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

    # ---- UP: euro rises next day ----
    # Short-term mean reversion after a sharp one-day euro drop
    out["up__big_1d_drop"] = (r1 < -0.2).astype(int)
    # One-day drop that is large relative to recent volatility
    out["up__1d_drop_vs_vol"] = ((r1 < 0) & (vol > 0) & (r1 / vol < -0.6)).astype(int)
    # Pullback over 1 day within a positive 20-day trend (buy the dip)
    out["up__dip_in_uptrend"] = ((r1 < -0.1) & (r20 > 0.5)).astype(int)
    # Emerging market currency after a single-day euro decline (EM carry reversal)
    out["up__em_1d_drop"] = ((em == 1) & (r1 < -0.15)).astype(int)
    # Late-week sessions after a euro drop
    out["up__latewk_after_drop"] = ((wd >= 3) & (r1 < -0.1)).astype(int)
    # Moderate positive 5-day momentum without overextension
    out["up__mild_5d_momentum"] = ((r5 > 0.1) & (r5 < 1.0) & (r1 <= 0.1)).astype(int)

    # ---- DOWN: euro falls next day ----
    # Reversal after a strong one-day euro gain
    out["down__big_1d_gain"] = (r1 > 0.1).astype(int)
    # Overextended 5-day rally tends to reverse
    out["down__5d_overextended"] = (r5 > 1.0).astype(int)
    # Persistent euro weakness over 20 days with continued 5-day weakness (trend continuation)
    out["down__neg_trend_cont"] = ((r20 < -0.3) & (r5 < -0.1) & (r1 > -0.2)).astype(int)
    # Small moves around zero in a negative 5-day window
    out["down__drift_neg_5d"] = ((r1.abs() < 0.1) & (r5 < -0.05)).astype(int)
    # Pegged / very low-volatility currencies with a non-negative last move
    out["down__pegged_flat_up"] = ((vol < 0.02) & (r1 >= 0) & (r5 > 0.005)).astype(int)
    # Mid-week, developed-market currency with little 1-day move
    out["down__midweek_dm_quiet"] = ((wd == 2) & (em == 0) & (r1 > -0.1) & (vol > 0.02)).astype(int)
    # Strong 20-day euro sell-off in EM: momentum persistence
    out["down__em_deep_selloff"] = ((em == 1) & (r20 < -3.0) & (r1 < 0) & (r1 > -0.3)).astype(int)

    return out
