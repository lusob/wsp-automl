import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    show = df["is_show_hn"].fillna(0)
    ask = df["is_ask_hn"].fillna(0)
    kind = df["link_kind"].fillna("other")
    words = df["title_words"]
    num = df["title_has_number"].fillna(0)
    q = df["title_has_question"].fillna(0)
    tag = df["title_has_year_or_pdf_tag"].fillna(0)
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]

    # popular evidence
    out["popular__us_daytime"] = (hour.between(11, 17)).astype(int)
    out["popular__big_news_not_night"] = ((kind == "big_news") & hour.between(8, 20)).astype(int)
    out["popular__non_show_github"] = ((kind == "github") & (show == 0)).astype(int)
    out["popular__weekend_or_fri"] = (wd.isin([4, 5, 6]) & hour.between(7, 18)).astype(int)
    out["popular__year_or_pdf_tag"] = (tag == 1).astype(int)
    out["popular__paper_link"] = (kind == "paper").astype(int)
    out["popular__medium_title_daytime"] = (words.between(8, 13) & hour.between(10, 17)).astype(int)

    # not evidence
    out["not__show_hn"] = (show == 1).astype(int)
    out["not__ask_hn"] = (ask == 1).astype(int)
    out["not__late_night_utc"] = ((hour <= 6) | (hour >= 22)).astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__video"] = (kind == "video").astype(int)
    out["not__very_short_title"] = (words <= 4).astype(int)
    out["not__text_or_blog"] = kind.isin(["text", "blog_platform"]).astype(int)
    out["not__midweek_evening"] = (wd.isin([1, 2]) & ((hour >= 18) | (hour <= 6))).astype(int)

    return out
