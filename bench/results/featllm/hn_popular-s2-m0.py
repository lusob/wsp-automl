import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    show = df["is_show_hn"].fillna(0)
    ask = df["is_ask_hn"].fillna(0)
    lk = df["link_kind"].fillna("other")
    tw = df["title_words"]
    num = df["title_has_number"].fillna(0)
    q = df["title_has_question"].fillna(0)
    tag = df["title_has_year_or_pdf_tag"].fillna(0)
    hr = df["utc_hour"]
    wd = df["weekday_mon0"]

    # --- popular ---
    out["popular__us_daytime_hour"] = hr.between(11, 17).fillna(False).astype(int)
    out["popular__nonshow_github"] = ((lk == "github") & (show == 0)).astype(int)
    out["popular__paper_or_tag"] = ((lk == "paper") | (tag == 1)).astype(int)
    out["popular__weekday_morning_us"] = (wd.between(0, 4) & hr.between(12, 16)).fillna(False).astype(int)
    out["popular__mid_length_title"] = tw.between(5, 12).fillna(False).astype(int)
    out["popular__text_ask_daytime"] = (((lk == "text") | (ask == 1)) & hr.between(13, 18)).fillna(False).astype(int)

    # --- not ---
    out["not__show_hn"] = (show == 1).astype(int)
    out["not__late_night_hour"] = (hr.between(0, 6) | (hr >= 22)).fillna(False).astype(int)
    out["not__video_link"] = (lk == "video").astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__very_short_or_long_title"] = ((tw <= 3) | (tw >= 14)).fillna(False).astype(int)
    out["not__weekend_post"] = (wd >= 5).fillna(False).astype(int)
    out["not__blog_platform"] = (lk == "blog_platform").astype(int)
    out["not__big_news_offhours"] = ((lk == "big_news") & ~hr.between(12, 18)).fillna(False).astype(int)
    return out
