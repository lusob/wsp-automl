import numpy as np
import pandas as pd

def rules(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    link = df["link_kind"].fillna("other").astype(str)
    words = pd.to_numeric(df["title_words"], errors="coerce")
    hour = pd.to_numeric(df["utc_hour"], errors="coerce")
    wd = pd.to_numeric(df["weekday_mon0"], errors="coerce")
    show = pd.to_numeric(df["is_show_hn"], errors="coerce").fillna(0)
    ask = pd.to_numeric(df["is_ask_hn"], errors="coerce").fillna(0)
    num = pd.to_numeric(df["title_has_number"], errors="coerce").fillna(0)
    q = pd.to_numeric(df["title_has_question"], errors="coerce").fillna(0)
    tag = pd.to_numeric(df["title_has_year_or_pdf_tag"], errors="coerce").fillna(0)

    # --- popular rules ---
    out["popular__other_site_no_number"] = ((link == "other_site") & (num == 0)).astype(int)
    out["popular__us_evening_hours"] = (hour.between(17, 22)).astype(int)
    out["popular__weekend_post"] = (wd >= 5).astype(int)
    out["popular__show_hn_external_site"] = ((show == 1) & (link != "github")).astype(int)
    out["popular__mid_long_title_other"] = ((link == "other_site") & words.between(9, 14) & (num == 0)).astype(int)
    out["popular__very_short_title"] = (words <= 5).astype(int) & (link == "other_site").astype(int) & (num == 0).astype(int)
    out["popular__late_night_utc"] = ((hour >= 21) | (hour <= 4)).astype(int)

    # --- not rules ---
    out["not__big_news_link"] = (link == "big_news").astype(int)
    out["not__title_has_number"] = (num == 1).astype(int)
    out["not__europe_morning"] = (hour.between(6, 12)).astype(int)
    out["not__question_or_ask"] = ((q == 1) | (ask == 1)).astype(int)
    out["not__github_link"] = (link == "github").astype(int)
    out["not__year_or_pdf_tag"] = (tag == 1).astype(int)
    out["not__blog_platform_or_video"] = (link.isin(["blog_platform", "video"])).astype(int)
    out["not__very_long_title"] = (words >= 15).astype(int)

    return out
