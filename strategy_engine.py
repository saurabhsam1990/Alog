"""
strategy_engine.py  -  candles, indicators and strategy rules.

Pure pandas/numpy (no Streamlit), so it can be tested on its own.
The dashboard (chartink_scanner_v2.py) reads strategies.json and calls
evaluate_strategy() from here.
"""

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ time
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))     # India has no DST


def now_ist() -> dt.datetime:
    """Current Indian time (naive). Streamlit Cloud runs in UTC, so never use datetime.now()."""
    return dt.datetime.now(IST).replace(tzinfo=None)


# Trading sessions: (start minute of the day in IST, length in minutes)
SESSIONS = {"nse": (9 * 60 + 15, 375),       # NSE equities 09:15 -> 15:30
            "mcx": (9 * 60, 870),            # MCX commodities 09:00 -> 23:30
            "global": (9 * 60, 1440)}        # 24h markets (Yahoo futures), day starts 09:00 IST
TIMEFRAMES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "6h": 360, "1d": 1440}


def base_minutes(tf_min: int) -> int:
    """Smallest download interval from which this timeframe can be built."""
    if tf_min == 1440:
        return 1440
    if tf_min == 5:
        return 5
    return 60 if tf_min % 60 == 0 else 15


# ------------------------------------------------------------ data files
def find_data_file(folder: Path, stems):
    """Finds e.g. scans.json / Scan.jason / strategies.json / Stratergies.json (any case)."""
    wanted = {f"{s}.{e}" for s in stems for e in ("json", "jason")}
    for f in sorted(Path(folder).iterdir()):
        if f.is_file() and f.name.lower() in wanted:
            return f
    return None


def lenient_json_loads(raw: bytes):
    """json.loads that forgives trailing commas and line breaks inside strings."""
    text = raw.decode("utf-8-sig")
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return json.loads(text, strict=False)


# --------------------------------------------------------------- candles
def to_timeframe(df, tf_min, include_live=False, merge_last=True, now=None, session="nse", min_bars=60):
    """
    Builds candles of `tf_min` minutes aligned to the session open (09:15 NSE, 09:00 MCX).
    df: open/high/low/close/volume, tz-naive IST index (bar START time).
    Returns (candles or None, reason).
    """
    now = now or now_ist()
    start, length = SESSIONS[session]
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"]).copy()
    if df.empty:
        return None, "No candles received"

    if tf_min == 1440:                                      # daily candles
        df.index = pd.to_datetime(df.index).normalize()
        if not include_live:
            today_done = now.time() >= dt.time(15, 30)
            df = df[(df.index.date < now.date()) | ((df.index.date == now.date()) & today_done)]
        return (df, "") if len(df) >= min_bars else (None, f"Only {len(df)} daily candles (need {min_bars}+)")

    shifted = df.index - pd.Timedelta(minutes=start)        # minutes since the session opened
    mins = np.asarray(shifted.hour * 60 + shifted.minute)
    keep = mins < length                                    # drop anything outside the session
    df, mins, day = df[keep], mins[keep], np.asarray(shifted.normalize())[keep]
    if df.empty:
        return None, "No candles inside the trading session"
    idx = mins // tf_min
    last_idx = (length - 1) // tf_min
    last_len = length - last_idx * tf_min                   # minutes in the short final candle
    merged = bool(merge_last and last_idx > 0 and last_len < tf_min / 2)
    if merged:                                              # e.g. 15:15-15:30 joins the 13:15 candle
        idx = np.where(idx == last_idx, last_idx - 1, idx)
    final_idx = last_idx - 1 if merged else last_idx

    df["day"], df["idx"] = day, idx
    g = df.groupby(["day", "idx"], sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")).reset_index()
    start_ts = g["day"] + pd.to_timedelta(start + g["idx"] * tf_min, unit="m")
    end_min = np.where(g["idx"] == final_idx, start + length, start + (g["idx"] + 1) * tf_min)
    end_ts = g["day"] + pd.to_timedelta(end_min, unit="m")
    g.index = start_ts
    g = g[["open", "high", "low", "close", "volume"]]
    if not include_live:
        g = g[(end_ts <= now).values]                       # drop the candle still forming
    return (g, "") if len(g) >= min_bars else (None, f"Only {len(g)} completed candles (need {min_bars}+)")


def heikin_ashi(df):
    ha = pd.DataFrame(index=df.index)
    ha["close"] = (df.open + df.high + df.low + df.close) / 4
    o = np.zeros(len(df))
    o[0] = (df.open.iloc[0] + df.close.iloc[0]) / 2
    hc = ha["close"].values
    for i in range(1, len(df)):
        o[i] = (o[i - 1] + hc[i - 1]) / 2
    ha["open"] = o
    ha["high"] = pd.concat([df.high, ha.open, ha.close], axis=1).max(axis=1)
    ha["low"] = pd.concat([df.low, ha.open, ha.close], axis=1).min(axis=1)
    ha["volume"] = df.volume
    return ha


# ------------------------------------------------------------ indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def sma(s, n):
    return s.rolling(n).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def supertrend(df, n=10, mult=3):
    h, l, c = df.high, df.low, df.close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    hl2 = (h + l) / 2
    ub, lb = (hl2 + mult * atr).values, (hl2 - mult * atr).values
    fu, fl = ub.copy(), lb.copy()
    line = np.full(len(df), np.nan)
    up = np.ones(len(df), dtype=bool)
    cv = c.values
    for i in range(1, len(df)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]) else fl[i - 1]
        up[i] = (cv[i] >= fl[i]) if up[i - 1] else (cv[i] > fu[i])
        line[i] = fl[i] if up[i] else fu[i]
    return pd.Series(line, index=df.index), pd.Series(up, index=df.index)


def _true_range(df):
    h, l, c = df.high, df.low, df.close
    return pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return _true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    """Wilder ADX. Returns (adx, +DI, -DI)."""
    up, dn = df.high.diff(), -df.low.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def slope_degrees(series, df, bars=10, atr_len=14):
    """
    Steepness of `series` over the last `bars` candles, in degrees.
    angle = atan( price change / (bars x ATR) ): 0 = flat, -45 = falling one ATR per candle.
    (Scale-free; it is NOT the same as the screen angle drawn by TradingView's angle tool.)
    """
    a = atr(df, atr_len).iloc[-1]
    if pd.isna(a) or a == 0 or len(series) <= bars:
        return float("nan")
    return float(np.degrees(np.arctan((series.iloc[-1] - series.iloc[-1 - bars]) / (bars * a))))


def macd(close, fast=12, slow=26, signal=9):
    m = ema(close, fast) - ema(close, slow)
    return m, ema(m, signal)


# ------------------------------------------------------------- strategies
RULE_TYPES = ("candle_color", "ema", "sma", "ema_cross", "ema_stack", "supertrend", "st_line",
              "rsi", "macd", "adx", "atr", "slope", "volume")
_CANDLES = {"heikin_ashi": "heikin_ashi", "heikin ashi": "heikin_ashi", "ha": "heikin_ashi",
            "normal": "normal", "regular": "normal", "candle": "normal", "candlestick": "normal"}


def norm_candle(name):
    key = str(name).strip().lower()
    if key not in _CANDLES:
        raise ValueError(f"unknown candle type '{name}' (use heikin_ashi or normal)")
    return _CANDLES[key]


def _isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_strategy(s):
    """Returns a list of problems (empty list = strategy is fine)."""
    errs = []
    if not isinstance(s, dict):
        return ["strategy must be an object { ... }"]
    if s.get("timeframe", "2h") not in TIMEFRAMES:
        errs.append(f"timeframe must be one of {list(TIMEFRAMES)}")
    if s.get("direction", "buy") not in ("buy", "sell"):
        errs.append("direction must be buy or sell")
    if s.get("market", "equity") not in ("equity", "commodity"):
        errs.append("market must be equity or commodity")
    try:
        norm_candle(s.get("candle", "heikin_ashi"))
    except ValueError as e:
        errs.append(str(e))
    rules = s.get("rules")
    if not isinstance(rules, list) or not rules:
        return errs + ["'rules' must be a non-empty list"]
    for i, r in enumerate(rules, 1):
        p = f"rule {i}: "
        if not isinstance(r, dict) or r.get("type") not in RULE_TYPES:
            errs.append(p + f"'type' must be one of {list(RULE_TYPES)}")
            continue
        t = r["type"]
        if "timeframe" in r and r["timeframe"] not in TIMEFRAMES:
            errs.append(p + f"timeframe must be one of {list(TIMEFRAMES)}")
        if "source" in r:
            try:
                norm_candle(r["source"])
            except ValueError as e:
                errs.append(p + str(e))
        if t == "candle_color" and r.get("color", "green") not in ("green", "red"):
            errs.append(p + "color must be green or red")
        if t in ("ema", "sma") and not _isnum(r.get("length")):
            errs.append(p + "needs a numeric 'length'")
        if t == "ema_cross" and not (_isnum(r.get("fast")) and _isnum(r.get("slow"))):
            errs.append(p + "needs numeric 'fast' and 'slow'")
        if t == "ema_stack":
            per = r.get("periods", [5, 15, 50])
            if not (isinstance(per, list) and len(per) >= 2 and all(_isnum(x) for x in per)):
                errs.append(p + "'periods' must be a list of 2+ numbers, shortest first")
            if r.get("order", "down") not in ("down", "up"):
                errs.append(p + "order must be down or up")
        if t == "st_line" and r.get("line", "red") not in ("red", "green"):
            errs.append(p + "line must be red or green")
        if t == "rsi" and not (_isnum(r.get("min")) or _isnum(r.get("max"))):
            errs.append(p + "needs 'min' and/or 'max'")
        if t == "adx" and not (_isnum(r.get("min")) or r.get("rising") is True or r.get("di") in ("up", "down")):
            errs.append(p + "needs 'min', 'rising': true and/or 'di': up/down")
        if t == "atr" and r.get("rising") is not True:
            errs.append(p + "needs 'rising': true")
        if t == "slope" and not (_isnum(r.get("min_degrees")) or _isnum(r.get("max_degrees"))):
            errs.append(p + "needs 'min_degrees' and/or 'max_degrees'")
        if t == "volume" and not (_isnum(r.get("min")) or _isnum(r.get("min_multiple"))):
            errs.append(p + "needs 'min' and/or 'min_multiple'")
        if r.get("position", "above") not in ("above", "below"):
            errs.append(p + "position must be above or below")
        if r.get("trend", "up") not in ("up", "down"):
            errs.append(p + "trend must be up or down")
        if r.get("state", "bullish") not in ("bullish", "bearish"):
            errs.append(p + "state must be bullish or bearish")
    return errs


def load_strategies(raw: bytes):
    """Returns (valid strategies dict, list of error texts)."""
    data = lenient_json_loads(raw)
    if not isinstance(data, dict):
        raise ValueError("strategies file must look like { \"Name\": { ... } }")
    good, errors = {}, []
    for name, s in data.items():
        problems = validate_strategy(s)
        if problems:
            errors.append(f"{name}: " + "; ".join(problems))
        else:
            good[str(name).strip()] = s
    return good, errors


def required_timeframes(strategy):
    """Timeframes the strategy needs, base timeframe first."""
    base = strategy.get("timeframe", "2h")
    out = [base]
    for r in strategy["rules"]:
        if r.get("enabled", True) is not False and r.get("timeframe", base) not in out:
            out.append(r["timeframe"])
    return out


def _label(rule, strategy):
    t = rule["type"]
    base = strategy.get("timeframe", "2h")
    tf = rule.get("timeframe", base)
    src = "HA" if norm_candle(rule.get("source", strategy.get("candle", "heikin_ashi"))) == "heikin_ashi" else "Candle"
    above = rule.get("position", "above") == "above"
    if t == "candle_color":
        lab = f"{src} {rule.get('color', 'green')}"
    elif t in ("ema", "sma"):
        lab = f"{src} close {'>' if above else '<'} {t.upper()}{rule['length']}"
    elif t == "ema_cross":
        lab = f"EMA{rule['fast']} {'>' if above else '<'} EMA{rule['slow']}"
    elif t == "ema_stack":
        per = rule.get("periods", [5, 15, 50])
        lab = "EMA " + ("<" if rule.get("order", "down") == "down" else ">").join(str(int(x)) for x in per)
    elif t == "supertrend":
        lab = f"{src} ST({rule.get('atr', 10)},{rule.get('multiplier', 3)}) {rule.get('trend', 'up')}"
    elif t == "st_line":
        lab = f"{src} close {'>' if above else '<'} ST {rule.get('line', 'red')} line"
    elif t == "rsi":
        lo, hi, n = rule.get("min"), rule.get("max"), rule.get("length", 14)
        rng = f"{lo}-{hi}" if lo is not None and hi is not None else (f"≥{lo}" if lo is not None else f"≤{hi}")
        lab = f"{src} RSI({n}) {rng}"
    elif t == "macd":
        lab = (f"MACD({rule.get('fast', 12)},{rule.get('slow', 26)},{rule.get('signal', 9)}) "
               f"{rule.get('state', 'bullish')}")
        if rule.get("cross_within"):
            lab += f" ≤{rule['cross_within']} bars"
    elif t == "adx":
        bits = [f"≥{rule['min']}"] if rule.get("min") is not None else []
        if rule.get("rising"):
            bits.append("rising")
        if rule.get("di"):
            bits.append(f"DI {rule['di']}")
        lab = f"ADX({rule.get('length', 14)}) " + " ".join(bits)
    elif t == "atr":
        lab = f"ATR({rule.get('length', 14)}) rising"
    elif t == "slope":
        lim = f"≤{rule['max_degrees']}°" if rule.get("max_degrees") is not None else f"≥{rule['min_degrees']}°"
        lab = f"Slope({rule.get('bars', 10)}) {lim}"
    elif t == "volume":
        lab = (f"Vol ≥ {rule['min_multiple']}x avg{rule.get('avg_length', 20)}"
               if rule.get("min_multiple") is not None else f"Vol ≥ {rule['min']:,}")
    else:
        lab = t
    return lab if tf == base else f"[{tf}] {lab}"


def rule_labels(strategy):
    """Unique column labels for the strategy's enabled rules, in order."""
    seen, out = {}, []
    for r in strategy["rules"]:
        if r.get("enabled", True) is False:
            continue
        lab = _label(r, strategy)
        seen[lab] = seen.get(lab, 0) + 1
        out.append(lab if seen[lab] == 1 else f"{lab} #{seen[lab]}")
    return out


def _rising(series, bars):
    bars = int(bars)
    return len(series) > bars and series.iloc[-1] > series.iloc[-1 - bars]


def _check(rule, sets, default_candle):
    """Evaluates one rule on the latest candle -> (ok, detail text)."""
    d = sets[norm_candle(rule.get("source", default_candle))]
    t, c = rule["type"], d.close
    above = rule.get("position", "above") == "above"
    if t == "candle_color":
        color = "green" if d.close.iloc[-1] > d.open.iloc[-1] else "red"
        return color == rule.get("color", "green"), color
    if t in ("ema", "sma"):
        ma = (ema if t == "ema" else sma)(c, int(rule["length"])).iloc[-1]
        if pd.isna(ma):
            return False, "n/a"
        return (c.iloc[-1] > ma if above else c.iloc[-1] < ma), f"{c.iloc[-1]:.2f} vs {ma:.2f}"
    if t == "ema_cross":
        f, s_ = ema(c, int(rule["fast"])).iloc[-1], ema(c, int(rule["slow"])).iloc[-1]
        return (f > s_ if above else f < s_), f"{f:.2f} / {s_:.2f}"
    if t == "ema_stack":
        per = [int(x) for x in rule.get("periods", [5, 15, 50])]
        vals = [ema(c, n).iloc[-1] for n in per]
        down = rule.get("order", "down") == "down"
        ok = all((vals[i] < vals[i + 1]) if down else (vals[i] > vals[i + 1]) for i in range(len(vals) - 1))
        return bool(ok), "EMA " + " / ".join(f"{v:.1f}" for v in vals)
    if t == "supertrend":
        line, up = supertrend(d, int(rule.get("atr", 10)), float(rule.get("multiplier", 3)))
        return bool(up.iloc[-1]) == (rule.get("trend", "up") == "up"), f"ST {line.iloc[-1]:.2f} {'up' if up.iloc[-1] else 'down'}"
    if t == "st_line":
        # Compares price with the last plotted value of the Supertrend's red (downtrend) or
        # green (uptrend) line, like TradingView's Color 1 / Color 0.
        line, up = supertrend(d, int(rule.get("atr", 10)), float(rule.get("multiplier", 3)))
        colour = rule.get("line", "red")
        seen = (line.where(~up) if colour == "red" else line.where(up)).dropna()
        if seen.empty:
            return True, f"no {colour} line yet"
        v = seen.iloc[-1]
        return bool(c.iloc[-1] > v if above else c.iloc[-1] < v), f"{c.iloc[-1]:.2f} vs {colour} {v:.2f}"
    if t == "rsi":
        v = rsi(c, int(rule.get("length", 14))).iloc[-1]
        if pd.isna(v):
            return False, "n/a"
        ok = (rule.get("min") is None or v >= rule["min"]) and (rule.get("max") is None or v <= rule["max"])
        return bool(ok), f"RSI {v:.1f}"
    if t == "macd":
        m, sg = macd(c, int(rule.get("fast", 12)), int(rule.get("slow", 26)), int(rule.get("signal", 9)))
        bull = m.iloc[-1] > sg.iloc[-1]
        ok = bull == (rule.get("state", "bullish") == "bullish")
        if ok and rule.get("cross_within"):                 # the cross must be recent ("fresh signal")
            diff = (m - sg).iloc[-(int(rule["cross_within"]) + 1):]
            ok = bool(((diff.shift() >= 0) & (diff < 0)).any() if not bull else ((diff.shift() <= 0) & (diff > 0)).any())
        if ok and rule.get("above_zero") is True:
            ok = m.iloc[-1] > 0
        return bool(ok), f"MACD {m.iloc[-1]:.2f}/{sg.iloc[-1]:.2f}"
    if t == "adx":
        a, pdi, mdi = adx(d, int(rule.get("length", 14)))
        ok = not pd.isna(a.iloc[-1])
        if rule.get("min") is not None:
            ok = ok and a.iloc[-1] >= rule["min"]
        if rule.get("rising"):
            ok = ok and _rising(a, rule.get("rising_bars", 3))
        if rule.get("di"):
            ok = ok and ((mdi.iloc[-1] > pdi.iloc[-1]) if rule["di"] == "down" else (pdi.iloc[-1] > mdi.iloc[-1]))
        return bool(ok), f"ADX {a.iloc[-1]:.1f} {'↑' if _rising(a, rule.get('rising_bars', 3)) else '↓'}"
    if t == "atr":
        a = atr(d, int(rule.get("length", 14)))
        return bool(_rising(a, rule.get("rising_bars", 3))), f"ATR {a.iloc[-1]:.2f}"
    if t == "slope":
        src = ema(c, int(rule["ema_length"])) if rule.get("ema_length") else c
        ang = slope_degrees(src, d, int(rule.get("bars", 10)))
        if pd.isna(ang):
            return False, "n/a"
        ok = (rule.get("max_degrees") is None or ang <= rule["max_degrees"]) and \
             (rule.get("min_degrees") is None or ang >= rule["min_degrees"])
        return bool(ok), f"{ang:.0f}°"
    if t == "volume":
        v = d.volume.iloc[-1]
        ok = rule.get("min") is None or v >= rule["min"]
        if rule.get("min_multiple") is not None:
            avg = d.volume.shift(1).rolling(int(rule.get("avg_length", 20))).mean().iloc[-1]
            ok = ok and not pd.isna(avg) and v >= rule["min_multiple"] * avg
        return bool(ok), f"vol {v:,.0f}"
    return False, "unknown rule"


def evaluate_strategy(frames, strategy):
    """
    frames: {timeframe name: normal candles}. Needs every timeframe in required_timeframes().
    Returns a dict with per-rule results and the final signal.
    """
    base = strategy.get("timeframe", "2h")
    cd = strategy.get("candle", "heikin_ashi")
    cache = {}

    def sets_for(tf):
        if tf not in cache:
            cache[tf] = {"normal": frames[tf], "heikin_ashi": heikin_ashi(frames[tf])}
        return cache[tf]

    labels = rule_labels(strategy)
    enabled = [r for r in strategy["rules"] if r.get("enabled", True) is not False]
    results = []
    for lab, r in zip(labels, enabled):
        try:
            ok, detail = _check(r, sets_for(r.get("timeframe", base)), cd)
        except Exception as e:                              # a bad rule never crashes the dashboard
            ok, detail = False, f"error: {str(e)[:40]}"
        results.append((lab, bool(ok), detail))
    passed = sum(ok for _, ok, _ in results)
    df = frames[base]
    return {"price": float(df.close.iloc[-1]), "last_bar": df.index[-1], "results": results,
            "passed": passed, "total": len(results),
            "signal_ok": bool(results) and passed == len(results)}


# ================================================================= history (for backtests)
def candle_ends(index, session="nse"):
    """Time at which each candle CLOSES (next candle's start, or the session end for the last one of a day)."""
    idx = pd.DatetimeIndex(index)
    if len(idx) and (idx.hour == 0).all() and (idx.minute == 0).all():       # daily candles
        return idx.normalize() + pd.Timedelta(hours=15, minutes=30)
    start, length = SESSIONS[session]
    shifted = idx - pd.Timedelta(minutes=start)
    day = shifted.normalize()
    day_end = day + pd.Timedelta(minutes=start + length)
    nxt = pd.Series(idx, index=range(len(idx))).shift(-1)
    nxt_day = pd.Series(day, index=range(len(idx))).shift(-1)
    same = (nxt_day == pd.Series(day, index=range(len(idx)))).values
    out = [n if s and pd.notna(n) else e for n, s, e in zip(nxt, same, day_end)]
    return pd.DatetimeIndex(out)


def rule_series(rule, sets, default_candle):
    """True/False for EVERY candle: the same logic as _check(), computed on the whole history at once.
    All indicators here only look backwards, so the value on candle i equals what the live check
    would have said using data up to candle i (no look-ahead)."""
    d = sets[norm_candle(rule.get("source", default_candle))]
    t, c = rule["type"], d.close
    above = rule.get("position", "above") == "above"
    ok = pd.Series(True, index=d.index)
    if t == "candle_color":
        res = (d.close > d.open) if rule.get("color", "green") == "green" else (d.close <= d.open)
    elif t in ("ema", "sma"):
        ma = (ema if t == "ema" else sma)(c, int(rule["length"]))
        res = (c > ma) if above else (c < ma)
    elif t == "ema_cross":
        f, s_ = ema(c, int(rule["fast"])), ema(c, int(rule["slow"]))
        res = (f > s_) if above else (f < s_)
    elif t == "ema_stack":
        per = [int(x) for x in rule.get("periods", [5, 15, 50])]
        vals, down = [ema(c, n) for n in per], rule.get("order", "down") == "down"
        res = ok.copy()
        for i in range(len(vals) - 1):
            res = res & ((vals[i] < vals[i + 1]) if down else (vals[i] > vals[i + 1]))
    elif t == "supertrend":
        _, up = supertrend(d, int(rule.get("atr", 10)), float(rule.get("multiplier", 3)))
        res = up if rule.get("trend", "up") == "up" else ~up
    elif t == "st_line":
        ln, up = supertrend(d, int(rule.get("atr", 10)), float(rule.get("multiplier", 3)))
        seen = (ln.where(~up) if rule.get("line", "red") == "red" else ln.where(up)).ffill()
        res = ((c > seen) if above else (c < seen)).where(seen.notna(), True)
    elif t == "rsi":
        v = rsi(c, int(rule.get("length", 14)))
        res = v.notna()
        if rule.get("min") is not None:
            res = res & (v >= rule["min"])
        if rule.get("max") is not None:
            res = res & (v <= rule["max"])
    elif t == "macd":
        m, sg = macd(c, int(rule.get("fast", 12)), int(rule.get("slow", 26)), int(rule.get("signal", 9)))
        bull = m > sg
        res = bull == (rule.get("state", "bullish") == "bullish")
        if rule.get("cross_within"):
            diff = m - sg
            crossed = ((diff.shift() <= 0) & (diff > 0)) if rule.get("state", "bullish") == "bullish" \
                else ((diff.shift() >= 0) & (diff < 0))
            res = res & (crossed.astype(float).rolling(int(rule["cross_within"]), min_periods=1).max() > 0)
        if rule.get("above_zero") is True:
            res = res & (m > 0)
    elif t == "adx":
        a, pdi, mdi = adx(d, int(rule.get("length", 14)))
        res = a.notna()
        if rule.get("min") is not None:
            res = res & (a >= rule["min"])
        if rule.get("rising"):
            res = res & (a > a.shift(int(rule.get("rising_bars", 3))))
        if rule.get("di"):
            res = res & ((mdi > pdi) if rule["di"] == "down" else (pdi > mdi))
    elif t == "atr":
        a = atr(d, int(rule.get("length", 14)))
        res = a > a.shift(int(rule.get("rising_bars", 3)))
    elif t == "slope":
        s = ema(c, int(rule["ema_length"])) if rule.get("ema_length") else c
        bars = int(rule.get("bars", 10))
        a = atr(d, 14).replace(0, np.nan)
        ang = np.degrees(np.arctan((s - s.shift(bars)) / (bars * a)))
        res = ang.notna()
        if rule.get("max_degrees") is not None:
            res = res & (ang <= rule["max_degrees"])
        if rule.get("min_degrees") is not None:
            res = res & (ang >= rule["min_degrees"])
    elif t == "volume":
        v = d.volume
        res = ok.copy()
        if rule.get("min") is not None:
            res = res & (v >= rule["min"])
        if rule.get("min_multiple") is not None:
            avg = v.shift(1).rolling(int(rule.get("avg_length", 20))).mean()
            res = res & avg.notna() & (v >= rule["min_multiple"] * avg)
    else:
        res = ~ok
    return res.fillna(False).astype(bool)


def _align(series, from_index, to_index, session):
    """Value of a higher-timeframe rule as known at the close of each base candle (no look-ahead)."""
    left = pd.DataFrame({"end": candle_ends(to_index, session), "_i": range(len(to_index))})
    right = pd.DataFrame({"end": candle_ends(from_index, session), "v": series.values.astype(float)})
    m = pd.merge_asof(left.sort_values("end"), right.sort_values("end"), on="end", direction="backward")
    out = m.sort_values("_i")["v"].fillna(0).values > 0
    return pd.Series(out, index=to_index)


def signal_series(frames, strategy, session="nse"):
    """(signal, rules table): signal[i] is True when ALL rules were true at the close of base candle i."""
    base = strategy.get("timeframe", "2h")
    cd = strategy.get("candle", "heikin_ashi")
    cache = {}

    def sets_for(tf):
        if tf not in cache:
            cache[tf] = {"normal": frames[tf], "heikin_ashi": heikin_ashi(frames[tf])}
        return cache[tf]

    labels = rule_labels(strategy)
    enabled = [r for r in strategy["rules"] if r.get("enabled", True) is not False]
    base_index, cols = frames[base].index, {}
    for lab, r in zip(labels, enabled):
        tf = r.get("timeframe", base)
        s = rule_series(r, sets_for(tf), cd)
        cols[lab] = s if tf == base else _align(s, frames[tf].index, base_index, session)
    table = pd.DataFrame(cols, index=base_index)
    signal = table.all(axis=1) if cols else pd.Series(False, index=base_index)
    return signal, table
