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

from strategy_engine import (TIMEFRAMES, base_minutes, evaluate_strategy, find_data_file,
                             lenient_json_loads, load_strategies, now_ist,
                             required_timeframes, rule_labels, to_timeframe)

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
    raw = yf.download(ticker, period="1y" if base_min == 1440 else "60d", interval=interval,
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


# ============================ WATCHLIST (unique stocks) ============================
WATCH_FILE = FOLDER / "watchlist.json"


def load_watchlist():
    try:
        data = json.loads(WATCH_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_watchlist():
    try:
        WATCH_FILE.write_text(json.dumps(ss.watchlist, indent=2), encoding="utf-8")
    except Exception:
        pass                                    # read-only folder: the list still works for this session


def update_watchlist(chk_df, strategy_name):
    """Adds every stock that passes the strategy. A symbol is only ever stored once."""
    stamp = f"{now_ist():%d-%b %H:%M}"
    for _, r in chk_df[chk_df["Signal"] == "BUY"].iterrows():
        sym, old = r["Stock"], ss.watchlist.get(r["Stock"])
        if old is None:
            ss.watchlist[sym] = {"first_seen": stamp, "last_seen": stamp,
                                 "price": r["Price"], "strategy": strategy_name}
        else:
            old.update(last_seen=stamp, price=r["Price"])
    save_watchlist()


# ============================ SCAN HISTORY (every Chartink stock, per day) ============================
HIST_FILE = FOLDER / "history.json"


def load_history():
    try:
        data = json.loads(HIST_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_history():
    try:
        HIST_FILE.write_text(json.dumps(ss.history), encoding="utf-8")
    except Exception:
        pass                                    # read-only folder: history still works for this session


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def record_scan(scan_name, df):
    """Stores every stock Chartink returned, once per day per scan (repeat refreshes only update it)."""
    if df is None or df.empty or "nsecode" not in df.columns:
        return
    n = now_ist()
    t = f"{n:%H:%M:%S}"
    day = ss.history.setdefault(f"{n:%Y-%m-%d}", {}).setdefault(scan_name, {})
    for _, r in df.iterrows():
        sym = str(r["nsecode"]).strip()
        if not sym:
            continue
        price, chg, vol = _f(r.get("close")), _f(r.get("per_chg")), _f(r.get("volume"))
        e = day.get(sym)
        if e is None:
            day[sym] = {"name": str(r.get("name", "")), "first_seen": t, "last_seen": t, "times": 1,
                        "first_price": price, "last_price": price, "last_chg": chg, "volume": vol,
                        "passed_by": []}
        else:
            e.update(last_seen=t, last_price=price, last_chg=chg, volume=vol)
            e["times"] = e.get("times", 0) + 1
    save_history()


def mark_passed(scan_name, symbols, strategy_name):
    """Remembers which of today's stocks also passed a strategy (at any refresh)."""
    day = ss.history.get(f"{now_ist():%Y-%m-%d}", {}).get(scan_name, {})
    changed = False
    for sym in symbols:
        e = day.get(sym)
        if e is not None and strategy_name not in e.setdefault("passed_by", []):
            e["passed_by"].append(strategy_name)
            changed = True
    if changed:
        save_history()


def merge_history(incoming):
    """Restore/merge a backup into the current history (existing entries are kept, counts take the larger)."""
    for d, scans in incoming.items():
        for sc, syms in scans.items():
            cur_day = ss.history.setdefault(d, {}).setdefault(sc, {})
            for sym, e in syms.items():
                cur = cur_day.get(sym)
                if cur is None:
                    cur_day[sym] = e
                else:
                    cur["first_seen"] = min(cur["first_seen"], e.get("first_seen", cur["first_seen"]))
                    cur["last_seen"] = max(cur["last_seen"], e.get("last_seen", cur["last_seen"]))
                    cur["times"] = max(cur.get("times", 0), e.get("times", 0))
                    cur["passed_by"] = sorted(set(cur.get("passed_by", [])) | set(e.get("passed_by", [])))
    save_history()


def history_rows(day_dict, scan_sel):
    """Unique stocks for one date (one scan, or all scans combined)."""
    scans = day_dict if scan_sel.startswith("All") else {scan_sel: day_dict.get(scan_sel, {})}
    merged = {}
    for sc, syms in scans.items():
        for sym, e in syms.items():
            m = merged.get(sym)
            if m is None:
                merged[sym] = {**e, "scans": [sc], "passed_by": list(e.get("passed_by", []))}
                continue
            m["first_seen"] = min(m["first_seen"], e["first_seen"])
            if e["last_seen"] > m["last_seen"]:
                m.update(last_seen=e["last_seen"], last_price=e["last_price"],
                         last_chg=e.get("last_chg"), volume=e.get("volume"))
            m["times"] += e.get("times", 0)
            m["scans"].append(sc)
            m["passed_by"] = sorted(set(m["passed_by"]) | set(e.get("passed_by", [])))
    rows = [{"Symbol": sym, "Name": m.get("name", ""), "Scan(s)": ", ".join(m["scans"]),
             "First seen": m["first_seen"], "Last seen": m["last_seen"], "Times seen": m["times"],
             "First price": m.get("first_price"), "Last price": m.get("last_price"),
             "Change %": m.get("last_chg"), "Volume": m.get("volume"),
             "Passed strategy": ", ".join(m["passed_by"])} for sym, m in merged.items()]
    return pd.DataFrame(rows).sort_values(["First seen", "Symbol"]).reset_index(drop=True) if rows else pd.DataFrame()


# ============================ PAGE + SESSION ============================
st.set_page_config(page_title="Chartink + Strategy Dashboard", layout="wide")
ss = st.session_state
for key, default in [("dhan", None), ("chartink_df", None), ("chartink_time", None),
                     ("checks", None), ("checks_time", None), ("checks_strategy", None),
                     ("orders", []), ("extra_scans", {}), ("active_name", None),
                     ("active_clause", None), ("uploaded_sig", None),
                     ("comm_df", None), ("comm_time", None), ("comm_strategy", None),
                     ("watchlist", None), ("history", None)]:
    ss.setdefault(key, default)
if ss.watchlist is None:
    ss.watchlist = load_watchlist()
if ss.history is None:
    ss.history = load_history()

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

st.title("📈 Chartink + Strategy Dashboard")
tab_stocks, tab_comm = st.tabs(["📈 Stocks (Chartink)", "🛢️ Commodities"])

# ============================ STOCKS TAB ============================
with tab_stocks:
    st.subheader("1️⃣ Chartink scan")
    status_ph = st.empty()

    def run_stock_checks():
        name = ss.get("strat_stock")
        strat = equity_strats.get(name)
        if strat is None or ss.chartink_df is None or ss.chartink_df.empty:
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
                  "seg": "NSE_EQ", "instr": "EQUITY", "session": "nse"}
                 for sym in ss.chartink_df["nsecode"].astype(str)]
        ss.checks = check_instruments(items, strat, "Stock", eq_source, include_live, merge_last, status_ph)
        ss.checks_time, ss.checks_strategy = now_ist(), name
        mark_passed(ss.active_name, ss.checks.loc[ss.checks["Signal"] == strat.get("direction", "buy").upper(), "Stock"], name)
        if strat.get("watchlist") and strat.get("direction", "buy") == "buy":
            update_watchlist(ss.checks, name)

    def do_scan(clause_text, name):
        """Scan Chartink AND re-check the strategy (both sections in one go)."""
        linked = [n for n, s in equity_strats.items() if name in s.get("scans", [])]
        if linked and ss.get("strat_stock") not in linked:
            ss["strat_stock"] = linked[0]
        try:
            with st.spinner(f"Scanning: {name} ..."):
                ss.chartink_df = run_chartink_scan(clause_text.strip())
                ss.chartink_time = now_ist()
                ss.active_name, ss.active_clause = name, clause_text
                record_scan(name, ss.chartink_df)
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
    if r1.button("🔄 Refresh both sections", disabled=not ss.active_clause):
        do_scan(ss.active_clause, ss.active_name)
    auto_s = r2.checkbox("Auto-refresh stocks")
    interval_s = r3.slider("Refresh every (seconds)", 30, 600, 60, step=30, disabled=not auto_s, key="int_s")

    if ss.chartink_df is not None:
        df1 = ss.chartink_df
        st.caption(f"Scan: **{ss.active_name}**  |  Last scan: {ss.chartink_time:%d-%b-%Y %H:%M:%S} IST  |  Matches: {len(df1)}")
        if df1.empty:
            st.info("No stocks matched right now.")
        else:
            st.dataframe(df1, use_container_width=True)

    st.divider()
    st.subheader("2️⃣ Strategy check")
    cur = ss.get("strat_stock")
    strat = equity_strats.get(cur)
    have_stocks = ss.chartink_df is not None and not ss.chartink_df.empty
    if strat is None:
        st.info("Pick a strategy above.")
    else:
        st.caption(f"{strat.get('direction', 'buy').upper()} rules ({strat.get('timeframe', '2h')} "
                   f"{strat.get('candle', 'heikin_ashi')} candles): " + "  •  ".join(rule_labels(strat)))
        if strat.get("description"):
            st.caption(strat["description"])
        if eq_source == "dhan" and ss.dhan is None:
            st.info("The Dhan data source is selected: connect Dhan in the sidebar, or switch the stock data source to Yahoo.")
        elif not have_stocks:
            st.info("No stocks to check yet. Click a scan first.")
        else:
            if ss.checks is None or ss.checks_strategy != cur:
                run_stock_checks()
            if ss.checks is not None:
                chk = ss.checks
                action = strat.get("direction", "buy").upper()
                hits = chk[chk["Signal"] == action]
                st.caption(f"Checked at {ss.checks_time:%H:%M:%S} IST  |  {action} signals: {len(hits)} of {len(chk)}")
                show_table(chk, strat)
                if hits.empty:
                    st.info(f"No stock satisfies all {action} rules right now.")
                elif action != "BUY":
                    st.info("SELL signals are shown for information only. Order buttons are available for BUY strategies.")
                else:
                    st.markdown("#### 🟢 Stocks ready to buy")
                    if ss.dhan is None:
                        st.caption("Connect Dhan in the sidebar to enable the BUY buttons.")
                    for _, r in hits.iterrows():
                        sym, price = r["Stock"], r["Price"]
                        qty = int(capital // price) if price else 0
                        a, b, c, d = st.columns([2, 2, 3, 1])
                        a.markdown(f"**{sym}**  \nPrice ₹{price}")
                        b.markdown(f"Qty: **{qty}**  \nApprox ₹{qty * price:,.0f}")
                        c.caption(str(r["Details"]))
                        if d.button("BUY", key=f"buy_{sym}", disabled=qty < 1 or ss.dhan is None):
                            try:
                                ok, msg = place_buy(ss.dhan, equity_ids()[sym], qty, dry_run)
                            except Exception as e:
                                ok, msg = False, str(e)[:200]
                            ss.orders.append({"Time": f"{now_ist():%H:%M:%S}", "Stock": sym, "Qty": qty,
                                              "Mode": "DRY RUN" if dry_run else "LIVE",
                                              "Result": "OK" if ok else "FAILED", "Response": msg})
                            (st.success if ok else st.error)(f"{sym}: {msg}")

    wl_on = any(st_.get("watchlist") for st_ in equity_strats.values())
    if wl_on or ss.watchlist:
        st.divider()
        st.subheader("⭐ Watchlist")
        st.caption("Every stock that passes a strategy marked \"watchlist\": true is added here once. "
                   "Repeat signals only update the 'Last signal' time. This is the dashboard's own list; "
                   "Dhan's API has no watchlist access, so copy the symbols into Dhan from here.")
        if not ss.watchlist:
            st.info("Empty so far. Stocks are added when they pass the strategy.")
        else:
            now_hits = set(ss.checks.loc[ss.checks["Signal"] == "BUY", "Stock"]) if ss.checks is not None else set()
            wl_df = pd.DataFrame([{"Symbol": k, "Added": v["first_seen"], "Last signal": v["last_seen"],
                                   "Price": v["price"], "Strategy": v["strategy"],
                                   "Signalling now": k in now_hits} for k, v in ss.watchlist.items()])
            st.dataframe(wl_df, use_container_width=True, hide_index=True)
            st.caption(f"{len(wl_df)} unique stock(s). Copy for Dhan:")
            st.code(", ".join(ss.watchlist), language="text")
            w1, w2, w3 = st.columns([2, 1, 1])
            gone = w1.multiselect("Remove from watchlist", list(ss.watchlist), key="wl_remove")
            if w1.button("Remove selected", disabled=not gone):
                for g_ in gone:
                    ss.watchlist.pop(g_, None)
                save_watchlist()
                st.rerun()
            w2.download_button("⬇️ Download CSV", wl_df.to_csv(index=False), file_name="watchlist.csv", mime="text/csv")
            if w3.button("🗑️ Clear watchlist"):
                ss.watchlist = {}
                save_watchlist()
                st.rerun()

    st.divider()
    st.subheader("📅 Scan history (every Chartink stock, unique per day)")
    st.caption("Every refresh adds its stocks here whether or not they pass a strategy. "
               "A stock appears once per day; repeat refreshes only update its last-seen time and count.")
    if not ss.history:
        st.info("Nothing recorded yet. Run a scan to start the history.")
    else:
        dates = sorted(ss.history, reverse=True)
        if ss.get("hist_date") not in dates or ss.get("hist_date") == ss.get("hist_prev_latest"):
            ss["hist_date"] = dates[0]          # follow the newest day unless you picked an older one
        ss["hist_prev_latest"] = dates[0]
        hc1, hc2 = st.columns(2)
        day_sel = hc1.selectbox("Date", dates, key="hist_date")
        scan_opts = ["All scans (unique)"] + list(ss.history[day_sel])
        if ss.get("hist_scan") not in scan_opts:
            ss["hist_scan"] = scan_opts[0]
        scan_sel = hc2.selectbox("Scan", scan_opts, key="hist_scan")
        hdf = history_rows(ss.history[day_sel], scan_sel)
        if hdf.empty:
            st.info("No stocks recorded for this selection.")
        else:
            st.caption(f"**{len(hdf)}** unique stock(s) on {day_sel}  |  "
                       f"{int((hdf['Passed strategy'] != '').sum())} also passed a strategy")
            st.dataframe(hdf, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download this day (CSV)", hdf.to_csv(index=False),
                               file_name=f"scan_history_{day_sel}.csv", mime="text/csv")
    with st.expander("💾 Backup / restore history"):
        st.caption("On Streamlit Cloud the saved file is wiped when the app restarts or redeploys. "
                   "Download a backup now and then; upload it to restore (it merges, nothing is overwritten).")
        st.download_button("⬇️ Download history.json", json.dumps(ss.history), file_name="history.json",
                           mime="application/json", disabled=not ss.history)
        hup = st.file_uploader("Restore from history.json", type=["json"], key="hist_up")
        if hup is not None and ss.get("hist_up_sig") != (hup.name, hup.size):
            try:
                merge_history(json.loads(hup.getvalue().decode("utf-8")))
                ss["hist_up_sig"] = (hup.name, hup.size)
                st.rerun()
            except Exception as e:
                st.error(f"Could not read file: {e}")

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
