"""
news.py - free headline news + a simple positive / negative score for a stock.

News:      Google News search feed (RSS). Free, no key. It is an unofficial feed: fine for personal use,
           but it can change or throttle, so every failure is handled quietly.
Sentiment: VADER (a small word-list scorer) plus finance words and phrases ("beats estimates",
           "profit falls", "downgrade" ...). It reads HEADLINES only, so it is a rough signal: it can be
           fooled by sarcasm or "falls despite strong results". Always read the headlines themselves.
"""
import datetime as dt
import re
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import requests

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:                                   # package missing: fall back to the finance rules only
    _VADER = None

# word-level scores on VADER's -4..+4 scale
_FIN_WORDS = {
    "surge": 2.5, "surges": 2.5, "soars": 2.8, "jumps": 2.2, "rallies": 2.3, "rally": 2.0, "gains": 1.8,
    "upgrade": 2.5, "upgraded": 2.5, "outperform": 2.3, "bullish": 2.5, "breakout": 1.8, "record": 1.5,
    "dividend": 1.5, "bonus": 1.2, "buyback": 1.5, "wins": 1.8, "bags": 1.8,
    "expansion": 1.5, "growth": 1.5, "beats": 2.0, "profit": 0.8, "boost": 1.8, "stake": 0.3,
    "falls": -2.2, "fall": -2.0, "plunges": -3.0, "plunge": -3.0, "slumps": -2.8, "tumbles": -2.8, "drops": -1.8,
    "downgrade": -2.5, "downgraded": -2.5, "bearish": -2.5, "loss": -2.2, "losses": -2.2, "fraud": -3.5,
    "probe": -2.2, "raid": -2.5, "raids": -2.5, "penalty": -2.2, "fine": -1.2, "default": -3.0, "defaults": -3.0,
    "debt": -1.0, "resigns": -1.8, "resignation": -1.8, "layoffs": -2.2, "ban": -2.2, "banned": -2.2,
    "scam": -3.5, "lawsuit": -2.0, "weak": -1.8, "miss": -2.0, "misses": -2.0, "cuts": -1.5, "halt": -1.8,
    "crash": -3.0, "selloff": -2.5, "sell-off": -2.5, "warning": -1.8, "notice": -0.8, "insolvency": -3.5,
    "upgrades": 2.5, "downgrades": -2.5, "raises": 0.8, "lifts": 1.2, "hikes": 0.6, "slashes": -1.5,
}
# everyday words that VADER scores as emotional but mean nothing in a market headline
# ("shares" alone would otherwise make every stock headline look positive)
_NEUTRAL = ["share", "shares", "interest", "support", "free", "alert", "active", "pay", "top", "charges",
            "like", "love", "hot", "focus", "lead", "leads", "stake", "order", "orders", "profit", "nifty", "sensex"]
# phrase rules: (regex, push to the score on a -1..+1 scale)
_PHRASES = [
    (r"\b(profit|revenue|earnings|sales|income)\b[^,.;:]{0,25}\b(rises?|jumps?|surges?|grows?|climbs?|soars?|up)\b", +0.5),
    (r"\b(profit|revenue|earnings|sales|income)\b[^,.;:]{0,25}\b(falls?|drops?|declines?|slumps?|dips?|down|slides?)\b", -0.5),
    (r"\bbeats? (street )?(estimates|expectations|forecasts?)\b", +0.5),
    (r"\b(miss(es)?|falls? short of|below) (street )?(estimates|expectations|forecasts?)\b", -0.5),
    (r"\b(target|price target) (raised|hiked|upped)\b|\b(raises|hikes|lifts|ups) (the )?(price )?target\b", +0.4),
    (r"\b(target|price target) (cut|lowered|slashed)\b|\b(cuts|lowers|slashes) (the )?(price )?target\b", -0.4),
    (r"\b(to|rated|rating) buy\b|\bbuy rating\b", +0.3),
    (r"\b(to|rated|rating) sell\b|\bsell rating\b", -0.3),
    (r"\b(bags?|wins?|secures?) (an? )?(order|contract)s?\b", +0.4),
    (r"\b52[- ]week high\b|\ball[- ]time high\b|\brecord high\b", +0.4),
    (r"\b52[- ]week low\b|\ball[- ]time low\b", -0.4),
    (r"\b(sebi|ed|cbi|income tax)\b[^,.;:]{0,20}\b(notice|probe|raid|order|penalty|ban)\b", -0.4),
    (r"\bdespite\b", 0.0),   # marker only: flagged as 'mixed' below
]
if _VADER is not None:
    _VADER.lexicon.update({w: 0.0 for w in _NEUTRAL})
    _VADER.lexicon.update(_FIN_WORDS)

POS_CUT, NEG_CUT = 0.2, -0.2

# sources that are social posts, forums or quote pages, not news
_BLOCKED_SOURCES = {"facebook", "instagram", "youtube", "x", "twitter", "reddit", "linkedin", "quora", "pinterest",
                    "tradingview", "stocktwits", "telegram", "tiktok", "whatsapp"}


def _ascii_share(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum(ch.isascii() for ch in letters) / len(letters) if letters else 1.0


def score_headline(title):
    """-1 (very negative) .. +1 (very positive)."""
    t = title.lower()
    if _VADER is not None:
        base = _VADER.polarity_scores(title)["compound"]
    else:                                           # tiny fallback: average of the finance words found
        hits = [v for w, v in _FIN_WORDS.items() if re.search(rf"\b{re.escape(w)}\b", t)]
        base = max(-1.0, min(1.0, sum(hits) / 4)) if hits else 0.0
    adj = sum(delta for pat, delta in _PHRASES if re.search(pat, t))
    if re.search(r"\bdespite\b", t):
        base *= 0.5                                 # "falls despite strong results": unreliable, soften it
    return max(-1.0, min(1.0, base + adj))


def label(score):
    return "Positive" if score >= POS_CUT else "Negative" if score <= NEG_CUT else "Neutral"


def _clean_name(name):
    n = re.sub(r"\b(limited|ltd\.?|pvt\.?|private|corporation|corp\.?|co\.?)\b", " ", name or "", flags=re.I)
    return re.sub(r"\s+", " ", n).strip()


def search_term(symbol, name=""):
    """Short search words for Google News, e.g. 'Chennai Petroleum' for CHENNPETRO."""
    words = _clean_name(name).split()
    return " ".join(words[:2]) if words else symbol


def _must_tokens(symbol, term):
    toks = {symbol.lower()}
    first = term.split()[0].lower() if term.split() else ""
    if len(first) >= 4:
        toks.add(first)
    return toks


def parse_feed(xml_text, now=None, days=7):
    """RSS text -> list of {title, source, time, link}. Newest first, duplicates removed."""
    now = now or dt.datetime.utcnow()
    out, seen = [], set()
    root = ET.fromstring(xml_text)
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        src_el = item.find("source")
        source = (src_el.text or "").strip() if src_el is not None else ""
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].strip()
        title = re.sub(r"\s+", " ", title)                                   # no line breaks in a headline
        if len(title) > 200:
            title = title[:197] + "..."
        if not title:
            continue
        if source.lower() in _BLOCKED_SOURCES or re.search(r"\b(NSE|BSE)\s*:\s*[A-Z0-9&-]+", title):
            continue                                                         # social post / quote page
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "")
            when = when.astimezone(dt.timezone.utc).replace(tzinfo=None)
        except Exception:
            continue
        if now - when > dt.timedelta(days=days):
            continue
        key = re.sub(r"[^a-z0-9]", "", title.lower())[:60]
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title, "source": source, "time": when + dt.timedelta(hours=5, minutes=30),
                    "link": (item.findtext("link") or "").strip()})
    return sorted(out, key=lambda r: r["time"], reverse=True)


def fetch_news(symbol, name="", term=None, days=7, limit=12, only_mentions=True):
    """Returns a list of scored headlines (may be empty). Raises on network errors."""
    term = term or search_term(symbol, name)
    q = f'"{term}" (stock OR shares OR results OR NSE) when:{int(days)}d'
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(q) + "&hl=en-IN&gl=IN&ceid=IN:en")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    items = parse_feed(r.text, days=days)
    if only_mentions:
        toks = _must_tokens(symbol, term)
        items = [i for i in items if any(t in i["title"].lower() for t in toks)]
    for i in items:
        if _ascii_share(i["title"]) < 0.6:           # e.g. Hindi: the scorer only understands English
            i["score"], i["label"] = None, "Not scored"
        else:
            i["score"] = score_headline(i["title"])
            i["label"] = label(i["score"])
    return items[:limit]


def summarize(items):
    """Overall verdict for one stock."""
    unscored = sum(i["label"] == "Not scored" for i in items)
    items = [i for i in items if i["score"] is not None]
    if not items:
        return {"Headlines": 0, "Unscored": unscored, "Positive": 0, "Negative": 0, "Neutral": 0, "Score": None, "Verdict": "No news"}
    pos = sum(i["label"] == "Positive" for i in items)
    neg = sum(i["label"] == "Negative" for i in items)
    avg = sum(i["score"] for i in items) / len(items)
    if pos and neg and abs(avg) < 0.3:
        verdict = "Mixed"                       # good and bad headlines roughly cancel out
    elif avg >= 0.15:
        verdict = "Positive"
    elif avg <= -0.15:
        verdict = "Negative"
    else:
        verdict = "Mixed" if pos or neg else "Neutral"
    return {"Headlines": len(items), "Positive": pos, "Negative": neg, "Neutral": len(items) - pos - neg,
            "Score": round(avg * 100), "Verdict": verdict}
