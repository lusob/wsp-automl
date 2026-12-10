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

    us_daytime = hour.between(13, 19)
    eu_us_morning = hour.between(8, 18)
    weekday = wd.between(0, 4)

    # popular rules
    out["popular__news_or_other_site"] = (kind.isin(["other_site", "big_news"]) & (show == 0) & (ask == 0)).astype(int)
    out["popular__short_title"] = (words.between(5, 9)).astype(int)
    out["popular__daytime_post"] = (eu_us_morning.fillna(False)).astype(int)
    out["popular__us_peak_weekday"] = ((us_daytime & weekday).fillna(False)).astype(int)
    out["popular__midweek"] = (wd.between(1, 3).fillna(False)).astype(int)
    out["popular__plain_statement_title"] = ((q == 0) & (show == 0) & (ask == 0) & words.between(5, 11)).astype(int)
    out["popular__big_news"] = (kind == "big_news").astype(int)

    # not rules
    out["not__show_hn"] = (show == 1).astype(int)
    out["not__ask_or_text_post"] = ((ask == 1) | (kind == "text_post")).astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__late_night_utc"] = ((hour.between(20, 23) | hour.between(0, 4)).fillna(False)).astype(int)
    out["not__long_title"] = (words >= 12).fillna(False).astype(int)
    out["not__niche_link"] = kind.isin(["github", "arxiv_paper", "video", "blog_platform"]).astype(int)
    out["not__weekend"] = (wd >= 5).fillna(False).astype(int)
    out["not__year_or_pdf_tag"] = (tag == 1).astype(int)

    return out
