import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    words = df["title_words"]
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]

    # --- popular ---
    out["popular__other_site_mid_title"] = ((lk == "other_site") & words.between(6, 11)).astype(int)
    out["popular__big_news_site"] = (lk == "big_news").astype(int) | (lk == "big_news_site").astype(int)
    out["popular__us_daytime_hour"] = (hour.between(10, 17)).fillna(False).astype(int)
    out["popular__midweek"] = (wd.between(1, 3)).fillna(False).astype(int)
    out["popular__plain_link_no_question"] = (
        (df["is_show_hn"].fillna(0) == 0) & (df["is_ask_hn"].fillna(0) == 0)
        & (df["title_has_question"].fillna(0) == 0) & (lk != "text_post")
    ).astype(int)
    out["popular__short_title_with_number"] = (
        (df["title_has_number"].fillna(0) == 1) & (words <= 8)
    ).fillna(False).astype(int)

    # --- not ---
    out["not__show_hn"] = (df["is_show_hn"].fillna(0) == 1).astype(int)
    out["not__ask_hn_or_text"] = ((df["is_ask_hn"].fillna(0) == 1) | (lk == "text_post")).astype(int)
    out["not__question_title"] = (df["title_has_question"].fillna(0) == 1).astype(int)
    out["not__long_title"] = (words >= 12).fillna(False).astype(int)
    out["not__late_night_utc"] = ((hour >= 20) | (hour <= 3)).fillna(False).astype(int)
    out["not__weekend"] = (wd >= 5).fillna(False).astype(int)
    out["not__niche_link_kind"] = lk.isin(["github", "arxiv_paper", "paper", "video", "blog_platform"]).astype(int)
    out["not__year_or_pdf_tag"] = (df["title_has_year_or_pdf_tag"].fillna(0) == 1).astype(int)

    return out
