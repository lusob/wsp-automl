import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    r1 = df["ret_1d_pct"].fillna(0.0)
    r5 = df["ret_5d_pct"].fillna(0.0)
    r20 = df["ret_20d_pct"].fillna(0.0)
    vol = df["vol_20d_pct"].fillna(df["vol_20d_pct"].median() if df["vol_20d_pct"].notna().any() else 0.25)
    wd = df["weekday_mon0"].fillna(-1)
    em = df["emerging_market"].fillna(0)

    # ---- UP: evidence the euro rises against the currency next day ----
    # Short-term mean reversion after a moderate 1-day dip
    out["up__mild_1d_dip_revert"] = ((r1 < -0.08) & (r1 > -0.4) & (vol > 0.15)).astype(int)
    # Strong 1-day gain with strong 5-day momentum (trend continuation)
    out["up__strong_momentum"] = ((r1 > 0.15) & (r5 > 0.5)).astype(int)
    # Oversold over a month in low-ish vol developed currency -> rebound
    out["up__dm_20d_oversold_revert"] = ((em == 0) & (r20 < -1.0) & (r5 > -1.6) & (vol < 0.45)).astype(int)
    # EM currency where the euro has drifted up over 20d (EM weakening trend)
    out["up__em_weakening_trend"] = ((em == 1) & (r20 > 0.3) & (r1 < 0.05) & (vol < 0.4)).astype(int)
    # Large 5-day gain in high vol, momentum
    out["up__high_vol_5d_up"] = ((vol > 0.35) & (r5 > 0.5) & (r1 > -0.1)).astype(int)
    # EM, Monday/Tuesday, after a 5d decline: reversal
    out["up__em_midweek_reversal"] = ((em == 1) & (wd.isin([2, 3])) & (r5 < -0.5) & (r1 < 0.1)).astype(int)

    # ---- DOWN: evidence the euro falls (or stays flat) against the currency ----
    # Pegged / quasi-pegged currencies (DKK, BGN-like): tiny vol, no upward drift
    out["down__pegged_low_vol"] = (vol < 0.05).astype(int)
    # Low-vol developed currency after small positive 5d/20d drift -> revert down
    out["down__dm_low_vol_drift_up"] = ((em == 0) & (vol < 0.2) & (r5 > -0.1) & (r20 > -0.3)).astype(int)
    # Very large 1-day drop: continuation of the euro selloff
    out["down__big_1d_drop"] = ((r1 < -0.45)).astype(int)
    # Persistent downtrend at multiple horizons
    out["down__multi_horizon_downtrend"] = ((r5 < -0.6) & (r20 < -1.4) & (r1 < -0.15)).astype(int)
    # EM after a large 20d run-up, now pulling back -> continued pullback
    out["down__em_overextended_pullback"] = ((em == 1) & (r20 > 0.9) & (r1 < -0.15) & (r5 < 0)).astype(int)
    # Friday after a 1-day gain with negative 5d: fade
    out["down__friday_fade"] = ((wd == 4) & ((r1 > 0.1) | (r5 < -0.8))).astype(int)
    # 5-day gain not confirmed by 1-day move: momentum exhausted
    out["down__exhausted_5d_up"] = ((r5 > 0.5) & (r1 < 0) & (em == 0)).astype(int)

    return out
