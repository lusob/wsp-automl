import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lk = df["link_kind"].fillna("")
    tw = df["title_words"]
    hr = df["utc_hour"]
    wd = df["weekday_mon0"]
    show = df["is_show_hn"].fillna(0)
    ask = df["is_ask_hn"].fillna(0)
    q = df["title_has_question"].fillna(0)
    tag = df["title_has_year_or_pdf_tag"].fillna(0)

    # popular evidence
    out["popular__other_site_link"] = ((lk == "other_site") & (show == 0) & (ask == 0)).astype(int)
    out["popular__weekend_post"] = (wd >= 5).astype(int)
    out["popular__us_evening_or_late"] = ((hr >= 21) | (hr <= 3)).astype(int)
    out["popular__us_morning_peak"] = ((hr >= 13) & (hr <= 17) & (wd <= 4)).astype(int)
    out["popular__year_or_pdf_tag"] = (tag == 1).astype(int)
    out["popular__short_title"] = (tw <= 6).astype(int)
    out["popular__paper_link"] = (lk == "paper").astype(int)

    # not evidence
    out["not__big_news_site"] = (lk == "big_news").astype(int)
    out["not__video_link"] = (lk == "video").astype(int)
    out["not__show_hn"] = (show == 1).astype(int)
    out["not__text_or_ask_post"] = ((lk == "text_post") | (ask == 1)).astype(int)
    out["not__question_title"] = (q == 1).astype(int)
    out["not__blog_platform"] = (lk == "blog_platform").astype(int)
    out["not__long_title"] = (tw >= 13).astype(int)
    out["not__github_link"] = (lk == "github").astype(int)
    return out
