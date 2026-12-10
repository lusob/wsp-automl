import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]
    words = df["title_words"]

    # popular evidence
    out["popular__weekend"] = (wd >= 5).fillna(False).astype(int)
    out["popular__late_night_us_evening"] = (hour.isin([21, 22, 23, 0, 1])).fillna(False).astype(int)
    out["popular__other_site_mid_title"] = ((lk == "other_site") & words.between(6, 12)).fillna(False).astype(int)
    out["popular__pdf_or_year_tag"] = (df["title_has_year_or_pdf_tag"] == 1).fillna(False).astype(int)
    out["popular__paper"] = (lk == "paper").astype(int)
    out["popular__us_morning"] = (hour.between(13, 17) & (wd <= 4)).fillna(False).astype(int)
    out["popular__no_question_plain"] = ((df["title_has_question"] != 1) & (df["is_show_hn"] != 1) & (df["is_ask_hn"] != 1) & (lk == "other_site")).fillna(False).astype(int)

    # not evidence
    out["not__show_hn"] = (df["is_show_hn"] == 1).fillna(False).astype(int)
    out["not__ask_hn_or_text"] = ((df["is_ask_hn"] == 1) | (lk == "text_post")).fillna(False).astype(int)
    out["not__question_title"] = (df["title_has_question"] == 1).fillna(False).astype(int)
    out["not__big_news"] = (lk == "big_news").astype(int)
    out["not__video_or_blog_platform"] = lk.isin(["video", "blog_platform"]).astype(int)
    out["not__long_title"] = (words >= 13).fillna(False).astype(int)
    out["not__europe_morning_weekday"] = (hour.between(4, 11) & (wd <= 4)).fillna(False).astype(int)
    out["not__github"] = (lk == "github").astype(int)
    return out
