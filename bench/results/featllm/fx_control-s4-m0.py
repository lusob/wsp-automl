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
    # Mean reversion after a sustained euro decline over 20 days
    out["up__ret20_strong_neg"] = (r20 < -1.0).astype(int)
    # Moderately negative 20d trend
    out["up__ret20_neg"] = (r20 < -0.1).astype(int)
    # Pegged / near-pegged currencies (DKK, BGN-type) with tiny volatility drift up
    out["up__tiny_vol_peg"] = (vol < 0.05).astype(int)
    # Short-term pullback within a longer downtrend tends to bounce
    out["up__neg5d_and_neg20d"] = ((r5 < -0.3) & (r20 < -0.5)).astype(int)
    # High volatility regime with negative 20d move: rebound
    out["up__highvol_neg20"] = ((vol > 0.3) & (r20 < 0)).astype(int)
    # Mid-week EM currency after a 20d euro decline
    out["up__em_midweek_neg20"] = ((em == 1) & (wd == 2) & (r20 < 0)).astype(int)

    # ---- DOWN: euro falls against the currency next business day ----
    # Mean reversion after a sustained euro rise over 20 days
    out["down__ret20_pos"] = (r20 > 0.05).astype(int)
    out["down__ret20_strong_pos"] = (r20 > 1.0).astype(int)
    # Strong 5-day rally tends to give back
    out["down__ret5_strong_pos"] = (r5 > 0.8).astype(int)
    # Positive 5d and 20d trend together: overextended euro
    out["down__pos5_pos20"] = ((r5 > 0) & (r20 > 0)).astype(int)
    # EM currency, normal volatility, non-negative 20d trend
    out["down__em_pos20"] = ((em == 1) & (r20 >= 0) & (vol > 0.1)).astype(int)
    # Monday with moderate vol and non-negative longer trend
    out["down__monday_floating"] = ((wd == 0) & (vol > 0.1) & (r20 > -1.0)).astype(int)
    # Low-but-nonpegged volatility with flat-ish 20d move: slight downside drift
    out["down__lowvol_flat"] = ((vol > 0.05) & (vol < 0.25) & (r20 > -0.2)).astype(int)

    return out
