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

    # ---- UP rules (euro rises next day) ----
    # Mean reversion after a sharp weekly euro decline
    out["up__rev_after_5d_drop"] = (r5 < -0.7).astype(int)
    # Mean reversion after a large 1-day drop
    out["up__rev_after_1d_drop"] = (r1 < -0.25).astype(int)
    # High volatility regimes: larger moves, observed up-skew in sample
    out["up__high_vol"] = (vol > 0.45).astype(int)
    # Strong positive 1-day momentum in a volatile regime
    out["up__big_1d_jump_highvol"] = ((r1 > 0.3) & (vol > 0.4)).astype(int)
    # Positive weekly and monthly trend in a volatile market (momentum)
    out["up__trend_highvol"] = ((r5 > 0) & (r20 > 0.5) & (vol > 0.35)).astype(int)
    # Friday moves into a Monday fixing on EM currencies after a dip
    out["up__fri_em_dip"] = ((wd == 4) & (em == 1) & (r5 < 0)).astype(int)

    # ---- DOWN rules (euro falls next day) ----
    # Low volatility, quiet markets: drift slightly down in sample
    out["down__low_vol"] = (vol < 0.3).astype(int)
    # Small 1-day move in a calm regime: no reversal impulse
    out["down__flat_1d_calm"] = ((r1.abs() < 0.1) & (vol < 0.35)).astype(int)
    # Overextended monthly rally, prone to pullback
    out["down__overextended_20d"] = ((r20 > 1.0) & (r5 > 0.5) & (vol < 0.4)).astype(int)
    # Mid-week (Thursday) EM pairs tended to fall
    out["down__thu_em"] = ((wd == 3) & (em == 1)).astype(int)
    # Mild positive 1-day return after negative week: fading bounce
    out["down__fading_bounce"] = ((r1 > 0) & (r1 < 0.2) & (r5 < -0.3)).astype(int)
    # Persistent 20-day decline with low vol: trend continuation down
    out["down__trend_down_calm"] = ((r20 < -0.4) & (vol < 0.35) & (r5 > -0.7)).astype(int)

    return out.fillna(0).astype(int)
