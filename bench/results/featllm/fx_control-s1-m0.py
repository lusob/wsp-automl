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

    # ---- up rules ----
    # strong short-term momentum continuation
    out["up__big_1d_gain"] = (r1 > 0.5).fillna(False).astype(int)
    # strong 20-day uptrend in a high-volatility regime
    out["up__strong_20d_trend_highvol"] = ((r20 > 1.2) & (vol > 0.4)).fillna(False).astype(int)
    # developed-market currency with positive 20d trend
    out["up__dm_pos_20d"] = ((em == 0) & (r20 > 1.0)).fillna(False).astype(int)
    # near-zero volatility (pegged currency) - ties tend to resolve up
    out["up__very_low_vol"] = (vol < 0.05).fillna(False).astype(int)
    # mild pullback in an otherwise flat market (mean reversion)
    out["up__mild_dip_midweek"] = ((r1 < 0) & (r1 > -0.25) & wd.isin([1, 2])).fillna(False).astype(int)
    # positive 1d and positive 5d in developed markets
    out["up__dm_pos_1d_5d"] = ((em == 0) & (r1 > 0.05) & (r5 > 0.1)).fillna(False).astype(int)

    # ---- down rules ----
    # negative 1d, 5d and 20d returns: persistent euro weakness
    out["down__all_neg"] = ((r1 < 0) & (r5 < 0) & (r20 < 0)).fillna(False).astype(int)
    # sharp 1d drop
    out["down__big_1d_drop"] = (r1 < -0.35).fillna(False).astype(int)
    # emerging market with moderate positive 5d move -> reversal
    out["down__em_5d_overextended"] = ((em == 1) & (r5 > 0.1) & (r1 < 0.8)).fillna(False).astype(int)
    # Friday effect for emerging markets
    out["down__em_friday"] = ((em == 1) & (wd == 4)).fillna(False).astype(int)
    # strongly negative 20d trend
    out["down__neg_20d_trend"] = (r20 < -1.5).fillna(False).astype(int)
    # low-volatility developed market with negative 1d return
    out["down__dm_lowvol_neg"] = ((em == 0) & (vol < 0.25) & (r1 < -0.02)).fillna(False).astype(int)

    return out
