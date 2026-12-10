import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]
    words = df["title_words"]

    # popular evidence
    out["popular__show_hn"] = (df["is_show_hn"].fillna(0) == 1).astype(int)
    out["popular__github_or_blog"] = lk.isin(["github", "blog_platform"]).astype(int)
    out["popular__paper_or_bignews"] = lk.isin(["paper", "big_news_site"]).astype(int)
    out["popular__us_morning_hours"] = hour.between(13, 17).fillna(False).astype(int) * 0 + hour.between(6, 10).fillna(False).astype(int)
    out["popular__weekday_midweek"] = wd.between(1, 3).fillna(False).astype(int)
    out["popular__has_number"] = (df["title_has_number"].fillna(0) == 1).astype(int)
    out["popular__ask_hn_weekday_morning"] = (
        (df["is_ask_hn"].fillna(0) == 1) & hour.between(6, 14).fillna(False)
    ).astype(int)

    # not evidence
    out["not__late_evening_utc"] = hour.between(19, 23).fillna(False).astype(int)
    out["not__weekend"] = (wd >= 5).fillna(False).astype(int)
    out["not__ask_hn_text"] = ((df["is_ask_hn"].fillna(0) == 1) | (lk == "text_post")).astype(int)
    out["not__video"] = (lk == "video").astype(int)
    out["not__question_title"] = (df["title_has_question"].fillna(0) == 1).astype(int)
    out["not__long_title"] = (words >= 11).fillna(False).astype(int)
    out["not__other_site_plain"] = (
        (lk == "other_site") & (df["is_show_hn"].fillna(0) == 0) & (df["title_has_number"].fillna(0) == 0)
    ).astype(int)
    out["not__year_or_pdf_tag"] = (df["title_has_year_or_pdf_tag"].fillna(0) == 1).astype(int)

    return out
