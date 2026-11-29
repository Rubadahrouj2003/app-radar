"""Live search and review scraping from Google Play (robust, with retries)."""
import time

import pandas as pd
from google_play_scraper import Sort, reviews, search

REVIEW_COLS = ["app_id", "app_name", "review_id", "content", "score", "thumbs_up", "at"]


def _retry(fn, attempts=3, delay=1.5):
    """Run fn(); on failure wait and try again. Re-raises the last error."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # network hiccup, rate limit, parsing error...
            last = e
            time.sleep(delay * (i + 1))
    raise last


def search_apps(query, lang="en", country="us", n_hits=10):
    """Return matching apps: [{appId, title, developer, score, icon}]. [] on any problem."""
    if not query or not query.strip():
        return []
    query = query.strip()
    try:
        results = _retry(lambda: search(query, lang=lang, country=country, n_hits=n_hits))
    except Exception:
        return []
    apps, seen = [], set()
    for r in results or []:
        app_id = r.get("appId")
        if not app_id or app_id in seen:  # skip results without id / duplicates
            continue
        seen.add(app_id)
        apps.append({
            "appId": app_id,
            "title": r.get("title") or app_id,
            "developer": r.get("developer") or "",
            "score": r.get("score"),
            "icon": r.get("icon"),
        })
    return apps


def fetch_reviews(app_id, app_name, count=300, lang="en", country="us"):
    """Fetch the newest reviews of one app. Returns an empty table if none / on error."""
    empty = pd.DataFrame(columns=REVIEW_COLS)
    try:
        result, _ = _retry(lambda: reviews(app_id, lang=lang, country=country,
                                           sort=Sort.NEWEST, count=int(count)))
    except Exception:
        return empty
    if not result:
        return empty
    df = pd.DataFrame(result)
    df = df.rename(columns={"reviewId": "review_id", "thumbsUpCount": "thumbs_up"})
    df["app_id"] = app_id
    df["app_name"] = app_name
    for c in REVIEW_COLS:
        if c not in df.columns:
            df[c] = None
    return df[REVIEW_COLS]
