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

    # ---- UP: evidence the euro rises vs the currency next business day ----
    # Mean reversion after a sharp weekly drop
    out["up__big_5d_drop_revert"] = (r5 < -1.0).fillna(False).astype(int)
    # Mean reversion after a sharp one-day drop
    out["up__big_1d_drop_revert"] = (r1 < -0.35).fillna(False).astype(int)
    # Strong 1-day euro rally tends to continue (momentum on large moves)
    out["up__big_1d_rally"] = (r1 > 0.8).fillna(False).astype(int)
    # High volatility regimes: EM currencies tend to weaken (euro up)
    out["up__high_vol_em"] = ((vol > 0.5) & (em == 1)).fillna(False).astype(int)
    # Strong positive 20d trend with high vol: trend persistence
    out["up__strong_trend_high_vol"] = ((r20 > 1.5) & (vol > 0.5)).fillna(False).astype(int)
    # Oversold month with an elevated but not extreme vol
    out["up__month_drop_oversold"] = ((r20 < -1.5) & (r20 > -3.0) & (r5 < 0.5)).fillna(False).astype(int)
    # Quiet day following a large weekly gain (consolidation then continuation)
    out["up__pos_5d_and_vol"] = ((r5 > 1.0) & (vol > 0.4)).fillna(False).astype(int)

    # ---- DOWN: evidence the euro falls vs the currency next business day ----
    # Very low volatility currencies (pegged/managed): drift slightly down
    out["down__low_vol"] = (vol < 0.15).fillna(False).astype(int)
    # Mondays: weak start to week for the euro in sample
    out["down__monday_small_move"] = ((wd == 0) & (r1.abs() < 0.35)).fillna(False).astype(int)
    # Mean reversion after a large 20d gain with modest vol
    out["down__overextended_month"] = ((r20 > 2.0) & (vol < 0.7) & (r1 > 0)).fillna(False).astype(int)
    # Moderate negative 5d move without capitulation: continuation of weakness
    out["down__mild_5d_weakness"] = ((r5 < -0.4) & (r5 > -1.0) & (r1 > -0.35)).fillna(False).astype(int)
    # Very large 20d drop: trend continuation down
    out["down__deep_month_slide"] = (r20 < -3.0).fillna(False).astype(int)
    # Developed currency, low-to-moderate vol, small daily move
    out["down__dm_calm"] = ((em == 0) & (vol < 0.3) & (r1.abs() < 0.35)).fillna(False).astype(int)
    # Small positive 1d euro move on a flat month: fade
    out["down__small_pos_flat_month"] = ((r1 > 0) & (r1 < 0.25) & (r20.abs() < 0.7)).fillna(False).astype(int)

    return out
