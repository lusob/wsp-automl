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
    # Short-term mean reversion after a sharp one-day euro drop
    out["up__sharp_1d_drop"] = (r1 < -0.28).astype(int)
    # Mean reversion after a weak week in a developed-market pair
    out["up__dm_weak_week"] = ((r5 < -0.4) & (em == 0) & (r20 < -0.3)).astype(int)
    # Momentum: strong positive week together with a positive month
    out["up__strong_momentum"] = ((r5 > 0.5) & (r20 > 0.5) & (vol > 0.35)).astype(int)
    # Emerging-market currency drift weaker (euro carry-adjusted drift up)
    out["up__em_positive_month"] = ((em == 1) & (r20 > 0) & (r20 < 1.5)).astype(int)
    # Small dip within a calm, slightly positive trend
    out["up__dip_in_uptrend"] = ((r1 < -0.05) & (r5 > 0) & (r20 > 0) & (vol < 0.4)).astype(int)
    # Friday positive day continuation
    out["up__friday_up"] = ((wd == 4) & (r1 > 0) & (em == 0)).astype(int)

    # ---- DOWN rules ----
    # Near-pegged / ultra-low-volatility currencies (e.g. DKK, BGN) rarely move up
    out["down__pegged_low_vol"] = (vol < 0.05).astype(int)
    # Low-volatility DM pair with a quiet small positive week
    out["down__calm_small_pos_week"] = ((vol < 0.2) & (r5 > 0) & (r5 < 0.4)).astype(int)
    # Persistent downtrend: weak week and weak month, momentum continues
    out["down__persistent_downtrend"] = ((r5 < -0.8) & (r20 < -1.4) & (r1 < -0.15)).astype(int)
    # Large 20-day rally in high-vol pair with negative last week: reversal
    out["down__rally_fading"] = ((r20 > 0.7) & (r5 < 0) & (r1 < 0)).astype(int)
    # Overextended positive week fading in DM pair
    out["down__dm_week_overextended"] = ((em == 0) & (r5 > 1.0) & (r1 < 0)).astype(int)
    # Monday after a large weekly decline / big shock in DM
    out["down__monday_shock"] = ((wd == 0) & (r1 < -0.4)).astype(int)
    # EM currency positive 1d jump but weak week: euro gives back
    out["down__em_bounce_weak_week"] = ((em == 1) & (r1 > 0.1) & (r5 < -0.3)).astype(int)

    return out
