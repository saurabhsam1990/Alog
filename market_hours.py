"""
market_hours.py - decides when the worker should scan.
Weekends and the dates listed in holidays.json are skipped. A short grace period after the close
lets the worker see the last candle of the day.
"""
import datetime as dt
import json
from pathlib import Path

SESSIONS = {"nse": (dt.time(9, 15), dt.time(15, 30)),
            "mcx": (dt.time(9, 0), dt.time(23, 30))}


def load_holidays(path):
    """holidays.json -> {"nse": {date, ...}, "mcx": {date, ...}}  (dates written as YYYY-MM-DD)"""
    out = {"nse": set(), "mcx": set()}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for market in out:
            for d in data.get(market, []):
                out[market].add(dt.date.fromisoformat(str(d)))
    except Exception:
        pass
    return out


def is_trading_day(market, day, holidays):
    return day.weekday() < 5 and day not in holidays.get(market, set())


def is_active(market, now, holidays, grace_minutes=10, close_override=None):
    """True while the market is open (plus a few minutes after the close)."""
    if not is_trading_day(market, now.date(), holidays):
        return False
    open_t, close_t = SESSIONS[market]
    if close_override:
        close_t = dt.time.fromisoformat(close_override)
    start = dt.datetime.combine(now.date(), open_t)
    end = dt.datetime.combine(now.date(), close_t) + dt.timedelta(minutes=grace_minutes)
    return start <= now <= end


def describe(market, now, holidays):
    if now.weekday() >= 5:
        return "weekend"
    if now.date() in holidays.get(market, set()):
        return "holiday"
    open_t, _ = SESSIONS[market]
    return "before open" if now.time() < open_t else "closed for the day"
