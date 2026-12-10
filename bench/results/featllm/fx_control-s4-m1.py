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
    # Mean reversion after a sustained euro decline over the month
    out["up__r20_strongly_negative"] = (r20 < -1.0).fillna(False).astype(int)
    # Mean reversion after a weak week
    out["up__r5_negative"] = (r5 < -0.35).fillna(False).astype(int)
    # Pegged / quasi-pegged currencies (DKK, BGN-like): tiny volatility, slight euro drift up
    out["up__pegged_low_vol"] = (vol < 0.02).fillna(False).astype(int)
    # Developed-market currencies tend to show euro upside in sample
    out["up__developed_market"] = (em == 0).fillna(False).astype(int)
    # Both week and month negative: oversold euro, rebound
    out["up__week_and_month_down"] = ((r5 < 0) & (r20 < -0.5)).fillna(False).astype(int)
    # Developed market with a negative 1-day move: bounce
    out["up__dm_daily_dip"] = ((em == 0) & (r1 < -0.1) & (r1 > -0.8)).fillna(False).astype(int)

    # ---- DOWN: euro falls next day ----
    # Mean reversion after a strong euro run over the month
    out["down__r20_strongly_positive"] = (r20 > 1.0).fillna(False).astype(int)
    # Mean reversion after a strong week for the euro
    out["down__r5_strongly_positive"] = (r5 > 0.8).fillna(False).astype(int)
    # Emerging-market currencies: euro tends to give back gains
    out["down__emerging_market"] = (em == 1).fillna(False).astype(int)
    # EM with positive monthly trend: reversal
    out["down__em_positive_month"] = ((em == 1) & (r20 > 0)).fillna(False).astype(int)
    # Positive daily and positive monthly move: overextended euro
    out["down__day_and_month_up"] = ((r1 > 0) & (r20 > 0.3) & (vol > 0.05)).fillna(False).astype(int)
    # Large single-day drop in a high-vol currency often continues
    out["down__big_daily_drop_high_vol"] = ((r1 < -0.35) & (vol > 0.25) & (r20 > -2.0)).fillna(False).astype(int)
    # Late-week moves in non-pegged currencies leaning negative
    out["down__late_week_nonpegged"] = ((wd >= 3) & (vol > 0.05) & (r20 > -1.5)).fillna(False).astype(int)

    return out
