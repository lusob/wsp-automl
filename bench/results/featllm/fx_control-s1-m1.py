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

    # ---- UP rules ----
    # Strong 20-day trend in euro's favour tends to persist (momentum)
    out["up__strong_20d_momentum"] = (r20 > 1.5).astype(int)
    # Large 1-day move with high volatility: continuation in trending regime
    out["up__big_move_high_vol"] = ((r1 > 0.5) & (vol > 0.35)).astype(int)
    # Developed-market currency with positive 20d trend
    out["up__dm_positive_trend"] = ((em == 0) & (r20 > 0.5)).astype(int)
    # Developed-market currency, mild 1-day dip: small reversal upward
    out["up__dm_small_dip"] = ((em == 0) & (r1 < 0) & (r1 > -0.15)).astype(int)
    # Very low volatility pegged/managed currency (euro drifts flat-to-up)
    out["up__very_low_vol"] = (vol < 0.12).astype(int) & (r5.abs() < 0.2).astype(int)
    # Positive 1d and 5d together with positive 20d in DM: aligned trend
    out["up__aligned_trend"] = ((r1 > 0) & (r5 > 0) & (r20 > 0) & (em == 0)).astype(int)

    # ---- DOWN rules ----
    # EM currency after a moderate 5-day euro rally: mean reversion
    out["down__em_5d_rally_revert"] = ((em == 1) & (r5 > 0.5) & (r20 < 3.0)).astype(int)
    # Persistent euro weakness over 20 days continues
    out["down__negative_20d_trend"] = ((r20 < -0.9) & (r5 < 0)).astype(int)
    # Sharp 1-day euro drop: continuation downward next day
    out["down__sharp_1d_drop"] = (r1 < -0.35).astype(int)
    # EM currency with negative 5-day drift
    out["down__em_negative_5d"] = ((em == 1) & (r5 < -0.4)).astype(int)
    # Friday EM moves after euro gain: weekend reversal
    out["down__friday_em_gain"] = ((wd == 4) & (em == 1) & (r1 > 0.1)).astype(int)
    # Moderate positive 1d move without strong long-term trend: fade
    out["down__fade_moderate_gain"] = ((r1 > 0.15) & (r1 < 0.5) & (r20 < 1.2) & (r5 > 0.1)).astype(int)

    return out
