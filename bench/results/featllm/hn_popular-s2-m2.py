import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    show = df["is_show_hn"].fillna(0)
    ask = df["is_ask_hn"].fillna(0)
    kind = df["link_kind"].fillna("other_site")
    words = df["title_words"]
    num = df["title_has_number"].fillna(0)
    q = df["title_has_question"].fillna(0)
    tag = df["title_has_year_or_pdf_tag"].fillna(0)
    hour = df["utc_hour"]
    wd = df["weekday_mon0"]

    us_work = hour.between(13, 18)
    eu_morning = hour.between(7, 12)
    late_night = hour.between(0, 5)
    weekday_peak = wd.between(0, 4)

    # popular rules
    out["popular__weekday_daytime"] = (weekday_peak & (eu_morning | us_work) & (show == 0) & (ask == 0)).astype(int)
    out["popular__big_news_daytime"] = ((kind == "big_news") & hour.between(8, 18)).astype(int)
    out["popular__paper_or_tag"] = ((kind == "paper") | (tag == 1)).astype(int)
    out["popular__github_non_show"] = ((kind == "github") & (show == 0)).astype(int)
    out["popular__thu_fri_morning"] = (wd.isin([3, 4]) & hour.between(7, 16) & (show == 0)).astype(int)
    out["popular__moderate_title_with_number"] = ((num == 1) & words.between(4, 12) & (show == 0)).astype(int)

    # not rules
    out["not__show_hn"] = (show == 1).astype(int)
    out["not__ask_hn"] = (ask == 1).astype(int)
    out["not__late_night_utc"] = (late_night | hour.isna()).astype(int)
    out["not__weekend"] = wd.isin([5, 6]).astype(int)
    out["not__video_or_text"] = kind.isin(["video", "text_post", "text"]).astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__blog_platform"] = (kind == "blog_platform").astype(int)
    out["not__long_title"] = (words >= 13).astype(int)

    return out
