import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    lk = df["link_kind"].fillna("other_site").astype(str)
    words = pd.to_numeric(df["title_words"], errors="coerce")
    hour = pd.to_numeric(df["utc_hour"], errors="coerce")
    wd = pd.to_numeric(df["weekday_mon0"], errors="coerce")
    show = pd.to_numeric(df["is_show_hn"], errors="coerce").fillna(0)
    ask = pd.to_numeric(df["is_ask_hn"], errors="coerce").fillna(0)
    num = pd.to_numeric(df["title_has_number"], errors="coerce").fillna(0)
    q = pd.to_numeric(df["title_has_question"], errors="coerce").fillna(0)
    tag = pd.to_numeric(df["title_has_year_or_pdf_tag"], errors="coerce").fillna(0)

    # --- popular rules ---
    out["popular__other_site_plain"] = ((lk == "other_site") & (show == 0) & (ask == 0) & (num == 0)).astype(int)
    out["popular__us_evening_hour"] = ((hour >= 17) & (hour <= 22)).astype(int)
    out["popular__midweek_thu"] = (wd == 3).astype(int)
    out["popular__show_hn_non_github"] = ((show == 1) & (lk != "github")).astype(int)
    out["popular__long_descriptive_title"] = ((words >= 12) & (words <= 14) & (num == 0)).astype(int)
    out["popular__very_short_title_site"] = ((words <= 5) & (lk == "other_site") & (num == 0)).astype(int)

    # --- not rules ---
    out["not__big_news_link"] = (lk == "big_news").astype(int)
    out["not__has_number"] = (num == 1).astype(int)
    out["not__year_or_pdf_tag"] = (tag == 1).astype(int)
    out["not__question_or_ask"] = ((q == 1) | (ask == 1)).astype(int)
    out["not__github_link"] = (lk == "github").astype(int)
    out["not__early_morning_utc"] = ((hour >= 0) & (hour <= 9) & ~((hour == 4) & (wd >= 5))).astype(int)
    out["not__weekday_friday"] = (wd == 4).astype(int)
    out["not__video_or_blog"] = lk.isin(["video", "blog_platform"]).astype(int)

    return out
