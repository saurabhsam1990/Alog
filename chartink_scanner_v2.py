"""
Chartink + Strategy Dashboard (Streamlit)

Files that must sit together in your GitHub repo:
  chartink_scanner_v2.py   this app
  strategy_engine.py       candles, indicators, rules
  scans.json               your Chartink conditions     {"Scan1": "( {cash} ... )"}
  strategies.json          your indicator strategies    (see the file for examples)
  commodities.json         optional commodity watch-list
  requirements.txt

Run:  streamlit run chartink_scanner_v2.py

SAFETY: "Dry run" is ON by default. Orders are only logged, not sent, until you untick it.
"""

import io
import json
import re
import time
import datetime as dt
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dhanhq import dhanhq

try:
    from dhanhq import DhanContext          # newer dhanhq (2.1+)
except ImportError:
    DhanContext = None

from storage import make_store
from notifier import SECRET_KEYS, configured_channels, phone_numbers, send_all, telegram_chats
from news import fetch_news, summarize as news_summary
from backtest import equity_curve, run_backtest, summarize
from strategy_chart import build_chart
from strategy_engine import (TIMEFRAMES, base_minutes, evaluate_strategy, find_data_file,
                             lenient_json_loads, load_strategies, now_ist,
                             required_timeframes, rule_labels, signal_series, to_timeframe)

FOLDER = Path(__file__).parent
LOOKBACK_DAYS = 60
SCAN_PAUSE = 0.25          # pause between Dhan data calls (rate limit)

SCREENER_URL = "https://chartink.com/screener/"
PROCESS_URL = "https://chartink.com/screener/process"
DEFAULT_CLAUSE = ("( {cash} ( latest close > latest sma( close,20 ) "
                   "and latest volume > 100000 ) )")
DEFAULT_COMMODITIES = {
    "Crude Oil": {"mcx": "CRUDEOIL", "yahoo": "CL=F"},
    "Gold": {"mcx": "GOLD", "yahoo": "GC=F"},
    "Silver": {"mcx": "SILVER", "yahoo": "SI=F"},
    "Natural Gas": {"mcx": "NATURALGAS", "yahoo": "NG=F"},
    "Copper": {"mcx": "COPPER", "yahoo": "HG=F"},
}


# ============================ CHARTINK ============================
def run_chartink_scan(scan_clause: str) -> pd.DataFrame:
    with requests.Session() as s:
        s.headers.update({
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/124.0 Safari/537.36")
        })
        r = s.get(SCREENER_URL, timeout=15)
        r.raise_for_status()
        tag = BeautifulSoup(r.text, "html.parser").find("meta", {"name": "csrf-token"})
        if tag is None:
            raise RuntimeError("Could not find CSRF token (Chartink may have changed its page).")
        resp = s.post(PROCESS_URL,
                      headers={"x-csrf-token": tag["content"], "Referer": SCREENER_URL},
                      data={"scan_clause": scan_clause}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    if "data" not in payload:
        raise RuntimeError(f"Unexpected response: {payload}")
    df = pd.DataFrame(payload["data"])
    if not df.empty:
        df = df.set_index("sr") if "sr" in df.columns else df.set_index(pd.RangeIndex(1, len(df) + 1))
    return df


# ============================ DATA FILES ============================
def parse_scans(name, raw: bytes) -> dict:
    """.json ({"name": "clause"} or [{"name":..,"clause":..}]) or .csv (name,clause)."""
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = [c.strip().lower() for c in df.columns]
        return {str(r["name"]).strip(): str(r["clause"]).strip() for _, r in df.iterrows()}
    data = lenient_json_loads(raw)
    if isinstance(data, dict):
        return {str(k).strip(): str(v).strip() for k, v in data.items()}
    return {str(d["name"]).strip(): str(d["clause"]).strip() for d in data}


def load_file_scans():
    f = find_data_file(FOLDER, ["scans", "scan"])
    if f is None:
        return {}, "No scans.json found in the same folder as the app.", None
    try:
        return parse_scans(f.name, f.read_bytes()), "", f.name
    except Exception as e:
        return {}, f"Could not read {f.name}: {e}", f.name


def load_file_strategies():
    f = find_data_file(FOLDER, ["strategies", "strategy", "stratergies", "stratergy"])
    if f is None:
        return {}, ["No strategies.json found in the same folder as the app."], None
    try:
        good, errs = load_strategies(f.read_bytes())
        return good, errs, f.name
    except Exception as e:
        return {}, [f"Could not read {f.name}: {e}"], f.name


def load_commodities():
    f = find_data_file(FOLDER, ["commodities", "commodity"])
    if f is None:
        return DEFAULT_COMMODITIES
    try:
        data = lenient_json_loads(f.read_bytes())
        return {str(k): v for k, v in data.items() if isinstance(v, dict)} or DEFAULT_COMMODITIES
    except Exception:
        return DEFAULT_COMMODITIES


# ============================ DHAN ============================
@st.cache_resource(show_spinner="Loading Dhan security list...")
def load_master():
    url = "https://images.dhan.co/api-data/api-scrip-master.csv"
    return pd.read_csv(io.StringIO(requests.get(url, timeout=60).text), low_memory=False)


@st.cache_resource(show_spinner=False)
def equity_ids():
    m = load_master()
    df = m[(m["SEM_EXM_EXCH_ID"] == "NSE") & (m["SEM_SERIES"] == "EQ")].dropna(subset=["SEM_SMST_SECURITY_ID"])
    ids = pd.to_numeric(df["SEM_SMST_SECURITY_ID"]).astype("int64").astype(str)
    return dict(zip(df["SEM_TRADING_SYMBOL"], ids))


@st.cache_data(ttl=3600, show_spinner=False)
def mcx_futures():
    """Nearest-expiry MCX future for every underlying, from Dhan's security list."""
    m = load_master()
    need = {"SEM_EXM_EXCH_ID", "SEM_INSTRUMENT_NAME", "SEM_SMST_SECURITY_ID", "SEM_EXPIRY_DATE", "SM_SYMBOL_NAME"}
    if not need.issubset(m.columns):
        raise RuntimeError("Dhan's security list has no MCX future columns: " + ", ".join(sorted(need - set(m.columns))))
    f = m[(m["SEM_EXM_EXCH_ID"] == "MCX") & (m["SEM_INSTRUMENT_NAME"] == "FUTCOM")].copy()
    f["exp"] = pd.to_datetime(f["SEM_EXPIRY_DATE"], errors="coerce").dt.date
    f = f[f["exp"] >= now_ist().date()].sort_values("exp")
    out = {}
    for name, grp in f.groupby("SM_SYMBOL_NAME"):
        r = grp.iloc[0]
        out[str(name).strip().upper()] = {"id": str(int(r["SEM_SMST_SECURITY_ID"])), "expiry": str(r["exp"])}
    return out


def dhan_login(client_id: str, token: str):
    dh = dhanhq(DhanContext(client_id, token)) if DhanContext else dhanhq(client_id, token)
    res = dh.get_fund_limits()          # simple call to verify the token works
    if not (isinstance(res, dict) and res.get("status") == "success"):
        raise RuntimeError(f"Dhan rejected the login: {str(res)[:200]}")
    return dh


def place_buy(dhan, sec_id, qty, dry_run):
    if dry_run:
        return True, "DRY RUN - no real order sent"
    r = dhan.place_order(security_id=sec_id, exchange_segment=dhan.NSE,
                         transaction_type=dhan.BUY, quantity=qty,
                         order_type=dhan.MARKET, product_type=dhan.CNC, price=0)
    ok = isinstance(r, dict) and r.get("status") == "success"
    return ok, str(r)[:300]


# ============================ CANDLE DOWNLOADS ============================
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)


@st.cache_data(ttl=60, show_spinner=False)
def _yahoo_raw(ticker, base_min):
    import yfinance as yf
    interval = {5: "5m", 15: "15m", 60: "60m", 1440: "1d"}[base_min]
    raw = yf.download(ticker, period="5y" if base_min == 1440 else "60d", interval=interval,
                      progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    idx = raw.index
    if getattr(idx, "tz", None) is not None:                 # -> Indian clock time, tz-naive
        idx = idx.tz_convert("UTC").tz_localize(None) + IST_OFFSET
    raw.index = idx
    return raw[["open", "high", "low", "close", "volume"]]


@st.cache_data(ttl=60, show_spinner=False)
def _dhan_raw(_dhan, sec_id, base_min, segment, instrument):
    if base_min == 1440:
        raise RuntimeError("Daily candles need the Yahoo data source")
    to_d = now_ist().date() + dt.timedelta(days=1)
    from_d = to_d - dt.timedelta(days=LOOKBACK_DAYS)
    res = {}
    for attempt in range(3):
        res = _dhan.intraday_minute_data(sec_id, segment, instrument,
                                         from_d.strftime("%Y-%m-%d"), to_d.strftime("%Y-%m-%d"), base_min)
        if isinstance(res, dict) and res.get("status") == "success":
            break
        txt = str(res).lower()
        if "dh-904" in txt or "rate" in txt or "too many" in txt:
            time.sleep(1.5 * (attempt + 1))
            continue
        break
    if not isinstance(res, dict) or res.get("status") != "success":
        raise RuntimeError("Dhan: " + str(res)[:300])
    d = res.get("data")
    if not isinstance(d, dict) or not d.get("close"):
        raise RuntimeError("Dhan returned no candles: " + str(res)[:150])
    df = pd.DataFrame(d)
    df.index = pd.to_datetime(df["timestamp"], unit="s") + IST_OFFSET
    return df[["open", "high", "low", "close", "volume"]]


def fetch_frames(inst, strategy, source, include_live, merge_last):
    """Downloads/builds every timeframe the strategy needs. Returns (frames dict | None, reason)."""
    frames = {}
    for tf in required_timeframes(strategy):
        tf_min = TIMEFRAMES[tf]
        base = base_minutes(tf_min)
        try:
            if source == "yahoo":
                raw = _yahoo_raw(inst["yahoo"], base)
            else:
                if not inst.get("dhan_id"):
                    return None, "Not found on Dhan"
                raw = _dhan_raw(ss.dhan, inst["dhan_id"], base, inst["seg"], inst["instr"])
        except Exception as e:
            return None, f"{tf}: {str(e)[:250]}"
        df, why = to_timeframe(raw, tf_min, include_live, merge_last, now_ist(), inst["session"])
        if df is None:
            return None, f"{tf}: {why}"
        frames[tf] = df
    return frames, ""


def check_instruments(items, strategy, label_col, source, include_live, merge_last, progress_ph):
    labels = rule_labels(strategy)
    action = strategy.get("direction", "buy").upper()
    rows, bar = [], progress_ph.progress(0.0, text="Checking...")
    for i, inst in enumerate(items, 1):
        row = {label_col: inst["label"], "Price": None, "Pass": "-", "Signal": "NO DATA"}
        row.update({lab: None for lab in labels})
        row.update({"Details": "", "Last candle": "", "Note": ""})
        try:
            frames, why = fetch_frames(inst, strategy, source, include_live, merge_last)
            if frames is None:
                row["Note"] = why
            else:
                res = evaluate_strategy(frames, strategy)
                row["Price"] = round(res["price"], 2)
                row["Pass"] = f"{res['passed']}/{res['total']}"
                for lab, ok, _ in res["results"]:
                    row[lab] = ok
                row["Details"] = " | ".join(d for _, _, d in res["results"])
                row["Last candle"] = f"{res['last_bar']:%d-%b %H:%M}"
                row["Signal"] = action if res["signal_ok"] else "WAIT"
            if source == "dhan":
                time.sleep(SCAN_PAUSE)
        except Exception as e:
            row["Signal"], row["Note"] = "ERR", str(e)[:150]
        rows.append(row)
        bar.progress(i / len(items), text=f"Checking {inst['label']} ({i}/{len(items)})")
    progress_ph.empty()
    return pd.DataFrame(rows)


def show_table(df, strategy):
    notes = df.loc[df["Note"].astype(str).str.len() > 0, "Note"]
    if not notes.empty:
        st.error("Some rows have no data. First message:")
        st.code(str(notes.iloc[0]), language="text")
    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config={"Note": st.column_config.TextColumn("Note", width="large")})


# ============================ STRATEGY CHART ============================
def chart_panel(inst, strategy, source, include_live, merge, key):
    """Candles + the strategy's indicators for one stock/commodity, with a rule-by-rule status table."""
    tfs = required_timeframes(strategy)
    c1, c2 = st.columns(2)
    if ss.get(f"{key}_tf") not in tfs:
        ss[f"{key}_tf"] = tfs[0]
    tf = c1.selectbox("Chart timeframe", tfs, key=f"{key}_tf")
    bars = c2.slider("Candles shown", 40, 300, 120, step=10, key=f"{key}_bars")
    frames, why = fetch_frames(inst, strategy, source, include_live, merge)
    if frames is None:
        st.warning(f"No chart data for {inst['label']}: {why}")
        return
    res = evaluate_strategy(frames, strategy)
    base_tf = strategy.get("timeframe", "2h")
    sig = trades = None
    if tf == base_tf:                                   # mark where all rules were true in the past
        try:
            sig, _ = signal_series(frames, strategy, inst["session"])
            trades, _ = run_backtest(frames[base_tf], sig, strategy.get("direction", "buy"))
        except Exception:
            sig = trades = None
    st.plotly_chart(build_chart(frames[tf], strategy, tf, inst["label"], bars, sig, trades), use_container_width=True)
    others = [t for t in tfs if t != tf]
    if others:
        st.caption("Rules on other timeframes (" + ", ".join(others) + ") are not drawn here; "
                   "pick that timeframe above to see them. They are all counted in the table below.")
    action = strategy.get("direction", "buy").upper()
    st.markdown(f"**{inst['label']}: {action if res['signal_ok'] else 'WAIT'}**  -  "
                f"{res['passed']}/{res['total']} rules met at the last completed candle ({res['last_bar']:%d-%b %H:%M})")
    st.dataframe(pd.DataFrame([{"Rule": l, "Met": "✅" if ok else "❌", "Details": d}
                               for l, ok, d in res["results"]]),
                 use_container_width=True, hide_index=True)


# ============================ BACKTEST ============================
BT_NOTE = ("Replays the strategy on the candles available: a signal is read at a candle's close, the trade starts at the "
           "next candle's open and ends at the open after any rule stops being true. No brokerage, taxes or slippage. "
           "Yahoo gives only about 60 days of intraday candles (1 year for daily), so treat results as a rough guide, "
           "not proof.")


@st.cache_data(ttl=600, show_spinner=False)
def get_news(symbol, name, term, days, only_mentions):
    return fetch_news(symbol, name, term or None, days, 12, only_mentions)


def bt_one(inst, strategy, source, include_live, merge):
    frames, why = fetch_frames(inst, strategy, source, include_live, merge)
    if frames is None:
        return None, why
    base = strategy.get("timeframe", "2h")
    sig, _ = signal_series(frames, strategy, inst["session"])
    trades, fwd = run_backtest(frames[base], sig, strategy.get("direction", "buy"))
    return {"label": inst["label"], "trades": trades, "fwd": fwd, "candles": len(frames[base]),
            "first": frames[base].index[0], "last": frames[base].index[-1]}, ""


def bt_combine(results, label):
    """Merge several instruments' results into one."""
    parts = []
    for r in results:
        t = r["trades"].copy()
        t.insert(0, "Instrument", r["label"])
        parts.append(t)
    trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    fwd = []
    for h in sorted({int(x) for r in results for x in r["fwd"]["Hold (candles)"]}):
        n = w = a = 0.0
        for r in results:
            row = r["fwd"][r["fwd"]["Hold (candles)"] == h]
            if not row.empty and row["Signals"].iloc[0] > 0:
                k = row["Signals"].iloc[0]
                n, a, w = n + k, a + k * row["Avg return %"].iloc[0], w + k * row["Win rate %"].iloc[0]
        fwd.append({"Hold (candles)": h, "Signals": int(n), "Avg return %": a / n if n else float("nan"),
                    "Win rate %": w / n if n else float("nan")})
    per = []
    for r in results:
        sm = summarize(r["trades"])
        per.append({"Instrument": r["label"], "Trades": sm.get("Trades", 0), "Win rate %": sm.get("Win rate %"),
                    "Avg return %": sm.get("Avg return %"), "Total return %": sm.get("Total return %")})
    return {"label": label, "trades": trades, "fwd": pd.DataFrame(fwd), "per": pd.DataFrame(per),
            "candles": sum(r["candles"] for r in results), "first": min(r["first"] for r in results),
            "last": max(r["last"] for r in results)}


def show_backtest(res):
    if not res:
        return
    if res.get("error"):
        st.warning(res["error"])
        return
    trades, sm = res["trades"], summarize(res["trades"])
    st.markdown(f"**{res['label']}**  -  {res['candles']:,} candles, {res['first']:%d-%b-%Y} to {res['last']:%d-%b-%Y}")
    if sm["Trades"] == 0:
        st.info("No completed trades in this history. The strategy's rules were rarely all true together.")
    else:
        m = st.columns(5)
        m[0].metric("Closed trades", sm["Trades"])
        m[1].metric("Win rate", f"{sm['Win rate %']:.0f}%")
        m[2].metric("Avg return / trade", f"{sm['Avg return %']:.2f}%")
        m[3].metric("Total return", f"{sm['Total return %']:.1f}%")
        m[4].metric("Max drawdown", f"{sm['Max drawdown %']:.1f}%")
        pf = "no losses" if sm["Profit factor"] == float("inf") else f"{sm['Profit factor']:.2f}"
        st.caption(f"Best {sm['Best %']:.2f}%  |  worst {sm['Worst %']:.2f}%  |  profit factor {pf}  |  "
                   f"average {sm['Avg candles held']:.1f} candles per trade")
        eq = equity_curve(trades)
        if len(eq) > 1:
            st.line_chart(eq, height=200)
    if "per" in res and not res["per"].empty:
        st.markdown("**By instrument**")
        st.dataframe(res["per"].round(2), use_container_width=True, hide_index=True)
    if not res["fwd"].empty:
        st.markdown("**Return after each new signal, with no exit rule**")
        st.dataframe(res["fwd"].round(2), use_container_width=True, hide_index=True)
    if len(trades):
        st.markdown("**Trades**")
        show = trades.copy()
        for col in ("Signal candle", "Entry time", "Exit time"):
            show[col] = pd.to_datetime(show[col]).dt.strftime("%d-%b %H:%M")
        st.dataframe(show.round(2), use_container_width=True, hide_index=True)


# ============================ TRACKED STOCKS (one running list) ============================

def _secret(key):
    try:
        return st.secrets[key]
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _make_store(sheet_id, creds_json):
    return make_store(FOLDER, sheet_id, creds_json)


def _set_tracked(data):
    ss.tracked, ss.tracked_loaded = data, time.time()


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def add_to_tracked(scan_name, df):
    """Adds every Chartink stock that is not tracked yet. Existing stocks are never duplicated.
    Returns how many NEW stocks were added."""
    if df is None or df.empty or "nsecode" not in df.columns:
        return 0
    stamp, new = f"{now_ist():%Y-%m-%d %H:%M}", [0]

    def edit(t):
        for _, r in df.iterrows():
            sym = str(r["nsecode"]).strip()
            if not sym:
                continue
            e = t.get(sym)
            if e is None:
                t[sym] = {"name": str(r.get("name", "")), "added": stamp, "scans": [scan_name],
                          "price_added": _f(r.get("close")), "last_in_scan": stamp}
                new[0] += 1
            else:
                e["last_in_scan"] = stamp
                if scan_name not in e.setdefault("scans", []):
                    e["scans"].append(scan_name)
    _set_tracked(store.update("tracked", edit))
    return new[0]


def add_manual(symbols):
    """Adds stocks you type in yourself (same list, same checks). Returns (added, already_there)."""
    stamp, added, had = f"{now_ist():%Y-%m-%d %H:%M}", [], []

    def edit(t):
        for sym in symbols:
            if sym in t:
                had.append(sym)
            else:
                t[sym] = {"name": "", "added": stamp, "scans": ["Manual"], "price_added": None, "last_in_scan": ""}
                added.append(sym)
    _set_tracked(store.update("tracked", edit))
    return added, had


def remove_tracked(symbols):
    _set_tracked(store.update("tracked", lambda t: [t.pop(x, None) for x in symbols]))


def merge_tracked(incoming):
    """Restore a backup: only stocks that are not tracked yet are added."""
    def edit(t):
        for sym, e in incoming.items():
            if sym not in t and isinstance(e, dict):
                t[sym] = e
    _set_tracked(store.update("tracked", edit))


def get_heartbeat():
    if time.time() - ss.get("hb_loaded", 0) > 10:
        ss.hb, ss.hb_loaded = store.load("heartbeat"), time.time()
    return ss.get("hb", {})


def worker_alive():
    try:
        seen = dt.datetime.strptime(get_heartbeat()["time"], "%Y-%m-%d %H:%M:%S")
        return (now_ist() - seen).total_seconds() < 15 * 60
    except Exception:
        return False


# ============================ ALERTS ============================


def alert_config():
    try:
        return {k: str(st.secrets[k]) for k in SECRET_KEYS if k in st.secrets}
    except Exception:
        return {}


def process_alerts(df, label_col, strategy_name, action, market):
    """Sends ONE message per check listing items that have just started signalling.
    A stock is alerted again only after it went back to WAIT and signals again.
    Skipped completely while the background worker is alive (the worker owns the alert memory)."""
    if worker_alive():
        return
    fresh = []

    def edit(state):
        for _, r in df.iterrows():
            key, cur = f"{market}|{strategy_name}|{r[label_col]}", r["Signal"]
            if cur == action and state.get(key) != action:
                fresh.append(f"{r[label_col]} {r['Price']}")
            if cur in (action, "WAIT"):                       # NO DATA / ERR never reset the state
                state[key] = cur
    store.update("alert_state", edit)
    if not fresh or not ss.get("alerts_on"):
        return
    text = f"{action} signal - {strategy_name}: " + ", ".join(fresh[:12]) + \
           (f" +{len(fresh) - 12} more" if len(fresh) > 12 else "") + f" ({now_ist():%d-%b %H:%M} IST)"
    for ch, ok, msg in send_all(alert_config(), text):
        ss.alert_log.append({"Time": f"{now_ist():%H:%M:%S}", "Channel": ch,
                             "Result": "OK" if ok else "FAILED", "Info": msg if not ok else text[:80]})


def render_strip(strat_stock, strat_comm):
    """Top-of-page summary tiles. Called at the END of the script so they reflect this run's results."""
    latest = store.load("latest") if time.time() - ss.get("latest_loaded", 0) > 10 else ss.get("latest", {})
    if latest is not ss.get("latest"):
        ss.latest, ss.latest_loaded = latest, time.time()
    today = f"{now_ist():%Y-%m-%d}"
    new_today = sum(1 for v in ss.tracked.values() if str(v.get("added", "")).startswith(today))
    s_act = (strat_stock or {}).get("direction", "buy").upper()
    c_act = (strat_comm or {}).get("direction", "sell").upper()
    if ss.checks is not None:
        sig_s = int((ss.checks["Signal"] == s_act).sum())
    else:
        sig_s = sum(1 for k, v in latest.items() if k.startswith("stock|") and v.get("signal") == s_act and k[6:] in ss.tracked)
    if ss.comm_df is not None:
        sig_c = int((ss.comm_df["Signal"] == c_act).sum())
    else:
        sig_c = sum(1 for k, v in latest.items() if k.startswith("commodity|") and v.get("signal") == c_act)
    hb = get_heartbeat()
    alive = worker_alive()
    with strip_ph.container():
        m = st.columns(6)
        m[0].metric("Tracked stocks", len(ss.tracked))
        m[1].metric(f"Stocks: {s_act}", sig_s)
        m[2].metric("Added today", new_today)
        m[3].metric(f"Commodities: {c_act}", sig_c)
        m[4].metric("Background worker", "Running" if alive else "Stopped",
                    delta=f"seen {hb['time'][11:16]} IST" if hb.get("time") else None, delta_color="off")
        last_ = ss.checks_time or (ss.comm_time if ss.comm_df is not None else None)
        m[5].metric("Last check", f"{last_:%H:%M}" if last_ else "-")


# ============================ PAGE + SESSION ============================
st.set_page_config(page_title="Chartink + Strategy Dashboard", layout="wide")
ss = st.session_state
for key, default in [("dhan", None), ("chartink_df", None), ("chartink_time", None),
                     ("checks", None), ("checks_time", None), ("checks_strategy", None),
                     ("orders", []), ("extra_scans", {}), ("active_name", None),
                     ("active_clause", None), ("uploaded_sig", None),
                     ("comm_df", None), ("comm_time", None), ("comm_strategy", None),
                     ("tracked", None), ("last_added", 0), ("alert_log", []), ("flash", None)]:
    ss.setdefault(key, default)

# Shared storage: a Google Sheet when configured in secrets (survives restarts, shared with the
# background worker), otherwise plain files next to the app.
try:
    _sa = _secret("gcp_service_account")
    store = _make_store(_secret("GSHEET_ID"), json.dumps(dict(_sa)) if _sa else None)
except Exception as _e:
    st.error(f"Google Sheet storage failed ({str(_e)[:200]}). Using local files instead.")
    store = make_store(FOLDER)
if ss.tracked is None or time.time() - ss.get("tracked_loaded", 0) > 10:
    _set_tracked(store.load("tracked"))      # picks up stocks the worker added in the background

# Files are re-read on every run, so edits on GitHub show up automatically
file_scans, scans_err, scans_file = load_file_scans()
ss.scans = {**file_scans, **ss.extra_scans}
strategies, strat_errs, strat_file = load_file_strategies()
equity_strats = {n: s for n, s in strategies.items() if s.get("market", "equity") == "equity"}
comm_strats = {n: s for n, s in strategies.items() if s.get("market") == "commodity"}
commodities = load_commodities()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("🔌 Dhan API")
    if ss.dhan is None:
        cid = st.text_input("Client ID")
        tok = st.text_input("Access Token", type="password")
        if st.button("Connect Dhan", type="primary"):
            try:
                with st.spinner("Connecting..."):
                    ss.dhan = dhan_login(cid.strip(), tok.strip())
                st.rerun()
            except Exception as e:
                st.error(f"Connection failed: {e}")
    else:
        st.success("Connected to Dhan")
        if st.button("Disconnect"):
            ss.dhan = None
            ss.checks = None
            ss.comm_df = None
            st.rerun()
    st.caption("Credentials stay in memory for this browser session only.")

    st.header("🛰️ Background worker")
    _hb = get_heartbeat()
    if worker_alive():
        st.success(f"Running. Last seen {_hb['time'][11:16]} IST ({_hb.get('status', '')})")
        st.caption(_hb.get("summary", ""))
        st.caption("The worker sends the alerts, so this page's alert switch is paused.")
    else:
        st.caption("Not running. Start worker.py on an always-on machine to scan and alert without this page open.")
    st.caption(f"Data storage: {store.kind}")

    st.header("📚 My files")
    if scans_err:
        st.error(scans_err)
    else:
        st.success(f"{len(file_scans)} scan(s) from {scans_file}")
    if strat_errs:
        for e in strat_errs:
            st.error(e)
    if strat_file and not strat_errs:
        st.success(f"{len(strategies)} strateg{'y' if len(strategies) == 1 else 'ies'} from {strat_file}")
    if st.button("🔄 Reload files"):
        st.rerun()
    st.caption("Edit scans.json / strategies.json / commodities.json on GitHub. Changes appear here automatically.")
    with st.expander("Temporary scans (this session only)"):
        up = st.file_uploader("Upload scans (.json or .csv)", type=["json", "csv"])
        if up is not None and ss.uploaded_sig != (up.name, up.size):
            try:
                ss.extra_scans.update(parse_scans(up.name, up.getvalue()))
                ss.uploaded_sig = (up.name, up.size)
                st.rerun()
            except Exception as e:
                st.error(f"Could not read file: {e}")
        new_name = st.text_input("Scan name")
        new_clause = st.text_area("Scan clause", height=100, key="new_clause")
        if st.button("Add for this session") and new_name.strip() and new_clause.strip():
            ss.extra_scans[new_name.strip()] = new_clause.strip()
            st.rerun()
        if ss.extra_scans:
            del_name = st.selectbox("Remove a temporary scan", ["-"] + list(ss.extra_scans))
            if del_name != "-" and st.button("Remove"):
                ss.extra_scans.pop(del_name, None)
                st.rerun()

    st.header("📊 Candle data")
    eq_label = st.radio("Stocks", ["Yahoo Finance (free)", "Dhan Data API (paid plan)"], index=0)
    eq_source = "yahoo" if eq_label.startswith("Yahoo") else "dhan"
    cm_label = st.radio("Commodities", ["Yahoo global futures (free proxy)", "Dhan MCX futures (Data API plan)"], index=0)
    comm_source = "yahoo" if cm_label.startswith("Yahoo") else "dhan"
    include_live = st.checkbox("Include the running (live) candle", value=False,
                               help="TradingView always includes the candle still forming. Tick this to match it.")
    merge_last = st.checkbox("Stocks: merge 3:15-3:30 into the previous candle", value=True)

    st.header("⚙️ Trade settings")
    capital = st.number_input("Capital per trade (₹)", min_value=500, value=10000, step=500)
    dry_run = st.checkbox("Dry run (don't send real orders)", value=True)
    if not dry_run:
        st.warning("LIVE MODE: Buy buttons will place real CNC market orders on Dhan.")

    st.header("🔔 Alerts")
    chans = configured_channels(alert_config())
    if chans:
        cfg_ = alert_config()
        st.success("Channels: " + ", ".join(
            f"Telegram ({len(telegram_chats(cfg_))} chat)" if c == "Telegram" else f"SMS ({len(phone_numbers(cfg_))} number)"
            for c in chans))
    else:
        st.caption("No channel set up. Add Telegram or Twilio keys in Streamlit secrets (see the setup notes).")
    alerts_on = st.checkbox("Send an alert when a stock / commodity starts signalling", value=False,
                            disabled=not chans, key="alerts_on")
    if st.button("Send a test alert", disabled=not chans):
        for ch, ok, msg in send_all(alert_config(), f"Test alert from your dashboard ({now_ist():%H:%M} IST)"):
            (st.success if ok else st.error)(f"{ch}: {msg}")
    if st.button("Reset alert memory", help="Forget which signals were already seen, so stocks that are signalling "
                                            "right now are alerted again at the next check."):
        store.save("alert_state", {})
        st.toast("Alert memory cleared. Click Refresh to re-alert current signals.")
    if ss.alert_log:
        with st.expander("Recent alerts"):
            st.dataframe(pd.DataFrame(ss.alert_log[-10:][::-1]), hide_index=True, use_container_width=True)

st.title("📈 Chartink + Strategy Dashboard")
strip_ph = st.empty()
tab_stocks, tab_comm = st.tabs(["📈 Stocks (Chartink)", "🛢️ Commodities"])

# ============================ STOCKS TAB ============================
with tab_stocks:
    st.subheader("1️⃣ Chartink scan")
    status_ph = st.empty()

    def run_stock_checks():
        """Checks the strategy for EVERY tracked stock (not only today's scan results)."""
        name = ss.get("strat_stock")
        strat = equity_strats.get(name)
        if strat is None or not ss.tracked:
            ss.checks = None
            return
        if eq_source == "dhan" and ss.dhan is None:
            ss.checks = None
            return
        ids = {}
        if eq_source == "dhan":
            try:
                ids = equity_ids()
            except Exception as e:
                st.error(f"Could not load Dhan security list: {e}")
                return
        items = [{"label": sym, "yahoo": f"{sym}.NS", "dhan_id": ids.get(sym),
                  "seg": "NSE_EQ", "instr": "EQUITY", "session": "nse"} for sym in list(ss.tracked)]
        ss.checks = check_instruments(items, strat, "Stock", eq_source, include_live, merge_last, status_ph)
        ss.checks_time, ss.checks_strategy = now_ist(), name
        process_alerts(ss.checks, "Stock", name, strat.get("direction", "buy").upper(), "stock")

    def do_scan(clause_text, name):
        """Scan Chartink, add new stocks to the tracked list, then re-check the strategy for all of them."""
        linked = [n for n, s in equity_strats.items() if name in s.get("scans", [])]
        if linked and ss.get("strat_stock") not in linked:
            ss["strat_stock"] = linked[0]
        try:
            with st.spinner(f"Scanning: {name} ..."):
                ss.chartink_df = run_chartink_scan(clause_text.strip())
                ss.chartink_time = now_ist()
                ss.active_name, ss.active_clause = name, clause_text
                ss.last_added = add_to_tracked(name, ss.chartink_df)
        except Exception as e:
            st.error(f"Scan failed: {e}")
            return
        ss.checks = None
        run_stock_checks()

    tab_saved, tab_custom = st.tabs(["📚 My scans", "✍️ Custom clause"])
    with tab_saved:
        if not ss.scans:
            st.info("No scans found. Add them to scans.json in your GitHub repo.")
        else:
            st.caption("Click a scan name to fetch its stocks and check the strategy.")
            names = list(ss.scans)
            for i in range(0, len(names), 4):
                cols = st.columns(4)
                for col, nm in zip(cols, names[i:i + 4]):
                    if col.button(nm, key=f"scan_{nm}", use_container_width=True,
                                  type="primary" if nm == ss.active_name else "secondary"):
                        do_scan(ss.scans[nm], nm)
    with tab_custom:
        custom = st.text_area("Scan clause", value=DEFAULT_CLAUSE, height=140)
        if st.button("🔴 Live Scan", type="primary"):
            do_scan(custom, "Custom clause")

    if equity_strats:
        if ss.get("strat_stock") not in equity_strats:
            ss["strat_stock"] = next(iter(equity_strats))
        st.selectbox("Strategy", list(equity_strats), key="strat_stock")
    else:
        st.warning("No stock strategies found in strategies.json.")

    r1, r2, r3 = st.columns([1.2, 1.2, 2])
    if r1.button("🔄 Refresh both sections", disabled=not (ss.active_clause or ss.tracked)):
        if ss.active_clause:
            do_scan(ss.active_clause, ss.active_name)
        else:
            run_stock_checks()
    auto_s = r2.checkbox("Auto-refresh stocks")
    interval_s = r3.slider("Refresh every (seconds)", 30, 600, 60, step=30, disabled=not auto_s, key="int_s")

    if ss.chartink_df is not None:
        df1 = ss.chartink_df
        st.caption(f"Scan: **{ss.active_name}**  |  Last scan: {ss.chartink_time:%d-%b-%Y %H:%M:%S} IST  |  "
                   f"Matches: {len(df1)}  |  New added to tracked list: {ss.last_added}")
        if df1.empty:
            st.info("No stocks matched right now.")
        else:
            st.dataframe(df1, use_container_width=True)

    st.divider()
    st.subheader("2️⃣ Tracked stocks & strategy check")
    if ss.flash:
        st.success(ss.flash)
        ss.flash = None
    st.caption("Every stock Chartink returns is added here once and stays until you remove it. "
               "New stocks from later refreshes and later days are added automatically. "
               "Each refresh re-checks the strategy for all tracked stocks.")
    cur = ss.get("strat_stock")
    strat = equity_strats.get(cur)
    if strat is None:
        st.info("Pick a strategy above.")
    else:
        st.caption(f"{strat.get('direction', 'buy').upper()} rules ({strat.get('timeframe', '2h')} "
                   f"{strat.get('candle', 'heikin_ashi')} candles): " + "  •  ".join(rule_labels(strat)))
        if strat.get("description"):
            st.caption(strat["description"])
    if not ss.tracked:
        st.info("No tracked stocks yet. Click a scan above and its stocks will be added here.")
    else:
        if strat is not None and ss.checks is not None and ss.checks_strategy != cur:
            run_stock_checks()                          # you switched strategy: re-check
        if eq_source == "dhan" and ss.dhan is None:
            st.info("The Dhan data source is selected: connect Dhan in the sidebar, or switch the stock data source to Yahoo.")
        today = f"{now_ist():%Y-%m-%d}"
        only_today = st.checkbox("Only stocks added today", value=False)
        action = strat.get("direction", "buy").upper() if strat else "BUY"

        def meta(sym):
            m = ss.tracked.get(sym, {})
            return m.get("name", ""), m.get("added", ""), ", ".join(m.get("scans", []))

        if ss.checks is not None:
            view = ss.checks[ss.checks["Stock"].isin(list(ss.tracked))].copy()
            view.insert(1, "Name", [meta(x)[0] for x in view["Stock"]])
            view.insert(2, "Added", [meta(x)[1] for x in view["Stock"]])
            view.insert(3, "Scan", [meta(x)[2] for x in view["Stock"]])
            view["_s"] = view["Signal"] != action
            view = view.sort_values(["_s", "Added"], ascending=[True, False]).drop(columns="_s")
            if only_today:
                view = view[view["Added"].str.startswith(today)]
            hits = view[view["Signal"] == action]
            unchecked = len(ss.tracked) - len(ss.checks[ss.checks["Stock"].isin(list(ss.tracked))])
            st.caption(f"{len(ss.tracked)} tracked  |  checked at {ss.checks_time:%H:%M:%S} IST  |  "
                       f"{action} signals: {len(hits)}" + (f"  |  {unchecked} not checked yet" if unchecked else ""))
            show_table(view.reset_index(drop=True), strat)
        else:
            view = pd.DataFrame([{"Stock": k, "Name": meta(k)[0], "Added": meta(k)[1], "Scan": meta(k)[2],
                                  "Price when added": ss.tracked[k].get("price_added")} for k in ss.tracked])
            if only_today:
                view = view[view["Added"].str.startswith(today)]
            hits = view.iloc[0:0]
            st.caption(f"{len(ss.tracked)} tracked  |  not checked yet in this session")
            st.dataframe(view.sort_values("Added", ascending=False), use_container_width=True, hide_index=True)
            st.info("Click **🔄 Refresh both sections** above to check the strategy for these stocks.")

        # ---- buy panel
        if ss.checks is not None and strat is not None:
            if hits.empty:
                st.info(f"No tracked stock satisfies all {action} rules right now.")
            elif action != "BUY":
                st.info("SELL signals are shown for information only. Order buttons are available for BUY strategies.")
            else:
                st.markdown("#### 🟢 Stocks ready to buy")
                if ss.dhan is None:
                    st.caption("Connect Dhan in the sidebar to enable the BUY buttons.")
                for _, r in hits.iterrows():
                    sym, price = r["Stock"], r["Price"]
                    qty = int(capital // price) if price else 0
                    a_, b_, c_, d_ = st.columns([2, 2, 3, 1])
                    a_.markdown(f"**{sym}**  \nPrice ₹{price}")
                    b_.markdown(f"Qty: **{qty}**  \nApprox ₹{qty * price:,.0f}")
                    c_.caption(str(r["Details"]))
                    if d_.button("BUY", key=f"buy_{sym}", disabled=qty < 1 or ss.dhan is None):
                        try:
                            ok, msg = place_buy(ss.dhan, equity_ids()[sym], qty, dry_run)
                        except Exception as e:
                            ok, msg = False, str(e)[:200]
                        ss.orders.append({"Time": f"{now_ist():%H:%M:%S}", "Stock": sym, "Qty": qty,
                                          "Mode": "DRY RUN" if dry_run else "LIVE",
                                          "Result": "OK" if ok else "FAILED", "Response": msg})
                        (st.success if ok else st.error)(f"{sym}: {msg}")

        # ---- manual removal
        st.markdown("##### Remove stocks")
        x1, x2, x3 = st.columns([3, 1, 1])
        gone = x1.multiselect("Choose stocks to remove from the tracked list", list(ss.tracked), key="trk_remove")
        if x2.button("Remove selected", disabled=not gone):
            remove_tracked(gone)
            st.rerun()
        if x3.button("🗑️ Clear all"):
            store.save("tracked", {})
            _set_tracked({})
            ss.checks = None
            st.rerun()
        with st.expander("💾 Backup / restore tracked list"):
            st.caption("Download a backup now and then; uploading merges it (stocks already tracked are kept). "
                       + ("Your list lives in a Google Sheet, so a backup is optional."
                          if store.kind == "Google Sheet"
                          else "Without a Google Sheet the saved file is wiped when Streamlit Cloud restarts."))
            st.download_button("⬇️ Download tracked.json", json.dumps(ss.tracked, indent=1),
                               file_name="tracked.json", mime="application/json")
            tup = st.file_uploader("Restore from tracked.json", type=["json"], key="trk_up")
            if tup is not None and ss.get("trk_up_sig") != (tup.name, tup.size):
                try:
                    merge_tracked(json.loads(tup.getvalue().decode("utf-8")))
                    ss["trk_up_sig"] = (tup.name, tup.size)
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not read file: {e}")

    st.markdown("##### Add your own stocks")
    ad1, ad2 = st.columns([3, 1])
    typed = ad1.text_input("NSE symbols, separated by commas (they are tracked and checked like the Chartink stocks)",
                           key="trk_add_text", placeholder="RELIANCE, TCS, SJVN")
    if ad2.button("Add to tracked", disabled=not typed.strip()):
        syms_ = list(dict.fromkeys(re.findall(r"[A-Z0-9&\-]+", typed.upper())))
        if syms_:
            added_, had_ = add_manual(syms_)
            ss.flash = (f"Added: {', '.join(added_) or 'none'}" +
                        (f"  |  already tracked: {', '.join(had_)}" if had_ else ""))
            if added_ and strat is not None and not (eq_source == "dhan" and ss.dhan is None):
                run_stock_checks()
            st.rerun()

    st.divider()
    st.subheader("3️⃣ Strategy chart")
    if strat is None or not ss.tracked:
        st.info("Pick a strategy and track at least one stock to see its chart.")
    else:
        names_ = list(ss.tracked)
        if ss.checks is not None:                       # stocks that are signalling come first
            sig_ = set(ss.checks.loc[ss.checks["Signal"] == strat.get("direction", "buy").upper(), "Stock"])
            names_ = sorted(names_, key=lambda x: (x not in sig_, x))
        sym_ = st.selectbox("Stock", names_, key="chart_stock")
        ids_ = {}
        if eq_source == "dhan":
            try:
                ids_ = equity_ids()
            except Exception:
                pass
        chart_panel({"label": sym_, "yahoo": f"{sym_}.NS", "dhan_id": ids_.get(sym_), "seg": "NSE_EQ",
                     "instr": "EQUITY", "session": "nse"}, strat, eq_source, include_live, merge_last, "chart_s")

    st.divider()
    st.subheader("4️⃣ Backtest")
    if strat is None or not ss.tracked:
        st.info("Pick a strategy and track at least one stock to run a backtest.")
    else:
        st.caption(BT_NOTE)
        sym_b = ss.get("chart_stock") if ss.get("chart_stock") in ss.tracked else next(iter(ss.tracked))
        ids_b = {}
        if eq_source == "dhan":
            try:
                ids_b = equity_ids()
            except Exception:
                pass
        mk = lambda sym: {"label": sym, "yahoo": f"{sym}.NS", "dhan_id": ids_b.get(sym), "seg": "NSE_EQ",
                          "instr": "EQUITY", "session": "nse"}
        b1, b2 = st.columns(2)
        if b1.button(f"▶ Backtest {sym_b}", key="bt_one_s"):
            r_, why_ = bt_one(mk(sym_b), strat, eq_source, include_live, merge_last)
            ss.bt_stock = r_ if r_ else {"error": f"No data for {sym_b}: {why_}"}
        if b2.button("▶ Backtest ALL tracked stocks", key="bt_all_s"):
            res_, bar_ = [], st.progress(0.0, text="Backtesting...")
            for i_, sym in enumerate(list(ss.tracked), 1):
                r_, _w = bt_one(mk(sym), strat, eq_source, include_live, merge_last)
                if r_:
                    res_.append(r_)
                bar_.progress(i_ / len(ss.tracked), text=f"{sym} ({i_}/{len(ss.tracked)})")
            bar_.empty()
            ss.bt_stock = bt_combine(res_, f"All tracked stocks ({len(res_)} with data)") if res_ else {"error": "No data for any stock."}
        show_backtest(ss.get("bt_stock"))

    st.divider()
    st.subheader("5️⃣ News & sentiment")
    st.caption("Free headlines from Google News, scored positive / negative by a simple word-based scorer. "
               "It reads headlines only, so it is a rough guide: it can misread sarcasm or mixed news. "
               "Read the headlines before you act on them.")
    if not ss.tracked:
        st.info("Track at least one stock to see its news.")
    else:
        sig_now = []
        if ss.checks is not None and strat is not None:
            sig_now = list(ss.checks.loc[ss.checks["Signal"] == strat.get("direction", "buy").upper(), "Stock"])
        n1, n2, n3 = st.columns([2, 1, 1])
        mode_ = n1.radio("Stocks", ["Signalling now", "Pick myself"], horizontal=True, key="news_mode",
                         index=0 if sig_now else 1)
        days_ = n2.slider("Last N days", 1, 30, 7, key="news_days")
        only_ = n3.checkbox("Only headlines naming the company", value=True, key="news_only")
        if mode_ == "Signalling now":
            picked = sig_now[:15]
            st.caption("Stocks: " + (", ".join(picked) if picked else "none are signalling right now"))
        else:
            picked = st.multiselect("Choose stocks", list(ss.tracked), key="news_pick")
        term_ = ""
        if len(picked) == 1:
            term_ = st.text_input("Search words (optional, if the default finds the wrong company)", key="news_term")
        if st.button("📰 Get news", disabled=not picked):
            out_, bar_ = {}, st.progress(0.0, text="Fetching news...")
            for i_, sym in enumerate(picked, 1):
                try:
                    out_[sym] = get_news(sym, ss.tracked.get(sym, {}).get("name", ""), term_, days_, only_)
                except Exception as e:
                    out_[sym] = f"Could not fetch news: {str(e)[:120]}"
                bar_.progress(i_ / len(picked), text=f"{sym} ({i_}/{len(picked)})")
            bar_.empty()
            ss.news_res, ss.news_time = out_, now_ist()
        res_ = ss.get("news_res")
        if res_:
            icon = {"Positive": "🟢", "Negative": "🔴", "Mixed": "🟡", "Neutral": "⚪", "No news": "⚫"}
            rows_ = []
            for sym, items in res_.items():
                sm_ = news_summary(items) if isinstance(items, list) else {"Verdict": "No news"}
                top_ = items[0]["title"] if isinstance(items, list) and items else (items if isinstance(items, str) else "")
                rows_.append({"Stock": sym, "Verdict": f"{icon.get(sm_['Verdict'], '')} {sm_['Verdict']}"
                                                       + (f" (+{sm_['Unscored']} unscored)" if sm_.get("Unscored") else ""),
                              "Score (-100..+100)": sm_.get("Score"), "Headlines": sm_.get("Headlines", 0),
                              "🟢": sm_.get("Positive", 0), "🔴": sm_.get("Negative", 0), "Latest": top_})
            st.caption(f"Fetched {ss.news_time:%H:%M} IST (results are kept for 10 minutes)")
            st.dataframe(pd.DataFrame(rows_), use_container_width=True, hide_index=True)
            for sym, items in res_.items():
                if isinstance(items, str):
                    st.warning(f"{sym}: {items}")
                    continue
                with st.expander(f"{sym}: {len(items)} headline(s)"):
                    if not items:
                        st.write("No recent headlines found. Try 'Search words' with the company's common name.")
                    for it in items:
                        em_ = {"Positive": "🟢", "Negative": "🔴", "Not scored": "❔"}.get(it["label"], "⚪")
                        title_ = it["title"].replace("[", "(").replace("]", ")")
                        sc_ = "not scored (not English)" if it["score"] is None else f"{it['score']:+.2f}"
                        st.markdown(f"{em_} {sc_}  [{title_}]({it['link']})  \n"
                                    f"<small>{it['source']}  |  {it['time']:%d-%b %H:%M} IST</small>", unsafe_allow_html=True)

    if ss.orders:
        st.divider()
        st.subheader("🧾 Order log (this session)")
        st.dataframe(pd.DataFrame(ss.orders), use_container_width=True, hide_index=True)

# ============================ COMMODITIES TAB ============================
with tab_comm:
    st.subheader("🛢️ Commodity strategy scan")
    comm_ph = st.empty()

    def run_comm_checks():
        strat = comm_strats.get(ss.get("strat_comm"))
        picked = ss.get("comm_pick") or []
        if strat is None or not picked:
            return
        if comm_source == "dhan" and ss.dhan is None:
            st.warning("Connect Dhan in the sidebar, or switch the commodity data source to Yahoo.")
            return
        fut = {}
        if comm_source == "dhan":
            try:
                fut = mcx_futures()
            except Exception as e:
                st.error(f"Could not read Dhan's MCX list: {e}")
                return
        items = []
        for nm in picked:
            c = commodities[nm]
            f = fut.get(str(c.get("mcx", "")).upper())
            items.append({"label": nm, "yahoo": c.get("yahoo"), "dhan_id": f["id"] if f else None,
                          "seg": "MCX_COMM", "instr": "FUTCOM",
                          "session": "mcx" if comm_source == "dhan" else "global"})
        ss.comm_df = check_instruments(items, strat, "Commodity", comm_source, include_live, False, comm_ph)
        ss.comm_time, ss.comm_strategy = now_ist(), ss.get("strat_comm")
        process_alerts(ss.comm_df, "Commodity", ss.get("strat_comm"), strat.get("direction", "sell").upper(), "commodity")

    if not comm_strats:
        st.info('No commodity strategies found. Add one with "market": "commodity" in strategies.json.')
    else:
        if ss.get("strat_comm") not in comm_strats:
            ss["strat_comm"] = next(iter(comm_strats))
        st.selectbox("Strategy", list(comm_strats), key="strat_comm")
        st.multiselect("Commodities", list(commodities), default=list(commodities), key="comm_pick")
        c1, c2, c3 = st.columns([1.2, 1.2, 2])
        go = c1.button("🔍 Scan commodities", type="primary")
        auto_c = c2.checkbox("Auto-refresh commodities")
        interval_c = c3.slider("Refresh every (seconds)", 30, 600, 120, step=30, disabled=not auto_c, key="int_c")
        if go:
            run_comm_checks()

        cs = comm_strats[ss["strat_comm"]]
        st.caption(f"{cs.get('direction', 'sell').upper()} rules on {', '.join(required_timeframes(cs))} "
                   f"({cs.get('candle', 'normal')} candles): " + "  •  ".join(rule_labels(cs)))
        if cs.get("description"):
            st.caption(cs["description"])
        if comm_source == "yahoo":
            st.warning("Yahoo data is global futures (USD, e.g. CL=F), not MCX prices, and trades almost 24 hours. "
                       "Candles are built from a 09:00 IST day start. Use it to see the trend, not exact MCX levels. "
                       "For MCX candles, choose Dhan MCX futures in the sidebar (needs Dhan's Data API plan).")
        if ss.comm_df is not None:
            action = comm_strats.get(ss.comm_strategy, cs).get("direction", "sell").upper()
            hits = ss.comm_df[ss.comm_df["Signal"] == action]
            st.caption(f"Checked at {ss.comm_time:%H:%M:%S} IST  |  {action} signals: {len(hits)} of {len(ss.comm_df)}")
            show_table(ss.comm_df, cs)
            if hits.empty:
                st.info(f"No commodity satisfies all {action} rules right now.")
            else:
                st.success(f"{action} signal: " + ", ".join(hits["Commodity"]))
            st.caption("Signals only. This dashboard does not place commodity futures orders.")

        st.divider()
        st.subheader("📊 Strategy chart")
        pick_ = ss.get("comm_pick") or list(commodities)
        nm_ = st.selectbox("Commodity", pick_, key="chart_comm")
        c_ = commodities[nm_]
        f_ = None
        if comm_source == "dhan" and ss.dhan is not None:
            try:
                f_ = mcx_futures().get(str(c_.get("mcx", "")).upper())
            except Exception:
                pass
        chart_panel({"label": nm_, "yahoo": c_.get("yahoo"), "dhan_id": f_["id"] if f_ else None,
                     "seg": "MCX_COMM", "instr": "FUTCOM", "session": "mcx" if comm_source == "dhan" else "global"},
                    cs, comm_source, include_live, False, "chart_c")

        st.divider()
        st.subheader("🧪 Backtest")
        st.caption(BT_NOTE + " Commodity candles here come from Yahoo's global futures, not MCX.")
        mkc = lambda nm: {"label": nm, "yahoo": commodities[nm].get("yahoo"), "dhan_id": None, "seg": "MCX_COMM",
                          "instr": "FUTCOM", "session": "global"}
        k1, k2 = st.columns(2)
        if k1.button(f"▶ Backtest {nm_}", key="bt_one_c"):
            r_, why_ = bt_one(mkc(nm_), cs, "yahoo", include_live, False)
            ss.bt_comm = r_ if r_ else {"error": f"No data for {nm_}: {why_}"}
        if k2.button("▶ Backtest ALL selected commodities", key="bt_all_c"):
            res_ = []
            for nm in pick_:
                r_, _w = bt_one(mkc(nm), cs, "yahoo", include_live, False)
                if r_:
                    res_.append(r_)
            ss.bt_comm = bt_combine(res_, f"All selected commodities ({len(res_)} with data)") if res_ else {"error": "No data."}
        show_backtest(ss.get("bt_comm"))

# ============================ SUMMARY TILES ============================
render_strip(equity_strats.get(ss.get("strat_stock")), comm_strats.get(ss.get("strat_comm")))

# ============================ AUTO REFRESH ============================
waits = []
if auto_s and ss.active_clause:
    waits.append(interval_s)
if comm_strats and auto_c and ss.comm_df is not None:
    waits.append(interval_c)
if waits:
    time.sleep(min(waits))
    if auto_s and ss.active_clause:
        do_scan(ss.active_clause, ss.active_name)
    if comm_strats and auto_c and ss.comm_df is not None:
        run_comm_checks()
    st.rerun()
