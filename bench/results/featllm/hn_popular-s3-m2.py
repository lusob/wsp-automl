import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    tw = pd.to_numeric(df["title_words"], errors="coerce")
    hr = pd.to_numeric(df["utc_hour"], errors="coerce")
    wd = pd.to_numeric(df["weekday_mon0"], errors="coerce")
    show = pd.to_numeric(df["is_show_hn"], errors="coerce").fillna(0)
    ask = pd.to_numeric(df["is_ask_hn"], errors="coerce").fillna(0)
    num = pd.to_numeric(df["title_has_number"], errors="coerce").fillna(0)
    q = pd.to_numeric(df["title_has_question"], errors="coerce").fillna(0)
    tag = pd.to_numeric(df["title_has_year_or_pdf_tag"], errors="coerce").fillna(0)

    # popular evidence
    out["popular__other_site_long_title"] = ((lk == "other_site") & (tw >= 12) & (num == 0)).astype(int)
    out["popular__us_afternoon_weekday"] = ((hr >= 17) & (hr <= 21) & (wd <= 4)).astype(int)
    out["popular__show_hn_long_title"] = ((show == 1) & (tw >= 10)).astype(int)
    out["popular__paper_or_tag"] = ((lk == "paper") | ((tag == 1) & (lk != "other_site"))).astype(int)
    out["popular__other_site_no_number"] = ((lk == "other_site") & (num == 0) & (tw >= 9)).astype(int)
    out["popular__weekend_quiet_other"] = ((wd >= 5) & (lk == "other_site") & (tw <= 6)).astype(int)

    # not evidence
    out["not__big_news"] = (lk == "big_news").astype(int)
    out["not__ask_hn"] = (ask == 1).astype(int)
    out["not__early_morning_utc"] = ((hr >= 3) & (hr <= 10)).astype(int)
    out["not__title_has_number_long"] = ((num == 1) & (tw >= 8)).astype(int)
    out["not__very_short_title"] = (tw <= 3).astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__github_non_show"] = ((lk == "github") & (show == 0)).astype(int)
    out["not__blog_or_video"] = (lk.isin(["blog_platform", "video", "text"])).astype(int)
    return out
