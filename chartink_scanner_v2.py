"""
Chartink Scanner + Dhan Buy Panel (Streamlit)

Install:  pip install streamlit requests beautifulsoup4 pandas numpy dhanhq yfinance
Run:      streamlit run chartink_scanner_v2.py

Section 1: Live Chartink scan (your scan clause)
Section 2: Checks those stocks against your strategy (2H Heikin Ashi, EMA 7,
           Supertrend 10/3, RSI < 80) using Dhan candles. Stocks that pass
           get a BUY button.

SAFETY: "Dry run" is ON by default. Orders are only printed, not sent, until
you untick it in the sidebar.
"""

import io
import json
import re
import time
from pathlib import Path
import datetime as dt

import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dhanhq import dhanhq

try:
    from dhanhq import DhanContext          # newer dhanhq (2.1+)
except ImportError:
    DhanContext = None

# ----------------------------- SETTINGS -----------------------------
RSI_LEN, RSI_HIGH = 14, 80
EMA_LEN = 7
ST_ATR, ST_MULT = 10, 3
SUPERTREND_ON_HA = True
RSI_ON_HA = True
LOOKBACK_DAYS = 60
MERGE_LAST_BAR = True      # 2H bars: 9:15-11:15, 11:15-13:15, 13:15-15:30
SCAN_PAUSE = 0.25          # pause between Dhan data calls (rate limit)

SCREENER_URL = "https://chartink.com/screener/"
PROCESS_URL = "https://chartink.com/screener/process"

DEFAULT_CLAUSE = (
    "( {cash} ( latest close > latest sma( close,20 ) "
    "and latest volume > 100000 ) )"
)


# ----------------------------- CHARTINK -----------------------------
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


# ----------------------------- DHAN HELPERS -----------------------------
@st.cache_resource(show_spinner="Loading Dhan security list...")
def load_security_ids():
    url = "https://images.dhan.co/api-data/api-scrip-master.csv"
    df = pd.read_csv(io.StringIO(requests.get(url, timeout=60).text), low_memory=False)
    df = df[(df["SEM_EXM_EXCH_ID"] == "NSE") & (df["SEM_SERIES"] == "EQ")]
    return dict(zip(df["SEM_TRADING_SYMBOL"], df["SEM_SMST_SECURITY_ID"].astype(str)))


def dhan_login(client_id: str, token: str):
    dh = dhanhq(DhanContext(client_id, token)) if DhanContext else dhanhq(client_id, token)
    res = dh.get_fund_limits()          # simple call to verify the token works
    if not (isinstance(res, dict) and res.get("status") == "success"):
        raise RuntimeError(f"Dhan rejected the login: {str(res)[:200]}")
    return dh


def _dhan_candles(dhan, sec_id):
    to_d = dt.date.today() + dt.timedelta(days=1)
    from_d = to_d - dt.timedelta(days=LOOKBACK_DAYS)
    res = {}
    for attempt in range(3):
        res = dhan.intraday_minute_data(sec_id, "NSE_EQ", "EQUITY",
                                        from_d.strftime("%Y-%m-%d"), to_d.strftime("%Y-%m-%d"), 60)
        if isinstance(res, dict) and res.get("status") == "success":
            return res
        txt = str(res).lower()
        if "dh-904" in txt or "rate" in txt or "too many" in txt:
            time.sleep(1.5 * (attempt + 1))
            continue
        return res
    return res


def _to_2h(df, include_live=False, merge_last=True):
    """60-min candles (IST, tz-naive index) -> (completed 2H candles, reason)."""
    df = df[["open", "high", "low", "close", "volume"]].dropna().copy()
    mins = df.index.hour * 60 + df.index.minute
    bucket = np.where(mins < 11 * 60 + 15, 0, np.where(mins < 13 * 60 + 15, 1, 2))
    if not merge_last:
        bucket = np.where(mins >= 15 * 60 + 15, 3, bucket)
    df["day"], df["b"], df["ts"] = df.index.date, bucket, df.index
    g = df.groupby(["day", "b"]).agg(open=("open", "first"), high=("high", "max"),
                                     low=("low", "min"), close=("close", "last"),
                                     volume=("volume", "sum"), ts=("ts", "first")).reset_index()
    ends = {0: (11, 15), 1: (13, 15), 2: (15, 30) if merge_last else (15, 15), 3: (15, 30)}
    g["end"] = [dt.datetime.combine(r.day, dt.time(*ends[r.b])) for r in g.itertuples()]
    if not include_live:
        g = g[g["end"] <= dt.datetime.now()]    # drop the bar still forming
    g.index = pd.to_datetime(g["ts"])
    g = g[["open", "high", "low", "close", "volume"]]
    if len(g) < 30:
        return None, f"Only {len(g)} completed 2H bars (need 30+)"
    return g, ""


def _yahoo_60m(symbol):
    import yfinance as yf
    raw = yf.download(symbol + ".NS", period="60d", interval="60m",
                      progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        return None, f"Yahoo returned no data for {symbol}.NS"
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    idx = raw.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    raw.index = idx
    return raw, ""


def _dhan_60m(dhan, sec_id):
    res = _dhan_candles(dhan, sec_id)
    d = res.get("data") if isinstance(res, dict) else None
    if not isinstance(res, dict) or res.get("status") != "success":
        return None, "Dhan: " + str(res)[:600]
    if not isinstance(d, dict) or not d.get("close"):
        return None, "Dhan returned no candles: " + str(res)[:150]
    df = pd.DataFrame(d)
    ts = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    df.index = ts.dt.tz_localize(None)
    return df, ""


def fetch_2h(dhan, sec_id, symbol, source="yahoo", include_live=False, merge_last=True):
    """Returns (2H candles or None, reason if None). source: 'yahoo' (free) or 'dhan' (needs Data API plan)."""
    df, why = _yahoo_60m(symbol) if source == "yahoo" else _dhan_60m(dhan, sec_id)
    if df is None:
        return None, why
    return _to_2h(df, include_live, merge_last)


# ----------------------------- INDICATORS -----------------------------
def heikin_ashi(df):
    ha = pd.DataFrame(index=df.index)
    ha["close"] = (df.open + df.high + df.low + df.close) / 4
    o = np.zeros(len(df))
    o[0] = (df.open.iloc[0] + df.close.iloc[0]) / 2
    for i in range(1, len(df)):
        o[i] = (o[i - 1] + ha["close"].iloc[i - 1]) / 2
    ha["open"] = o
    ha["high"] = pd.concat([df.high, ha.open, ha.close], axis=1).max(axis=1)
    ha["low"] = pd.concat([df.low, ha.open, ha.close], axis=1).min(axis=1)
    return ha


def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def supertrend(df, n, mult):
    h, l, c = df.high, df.low, df.close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    hl2 = (h + l) / 2
    ub, lb = (hl2 + mult * atr).values, (hl2 - mult * atr).values
    fu, fl = ub.copy(), lb.copy()
    st_ = np.full(len(df), np.nan)
    up = np.ones(len(df), dtype=bool)
    cv = c.values
    for i in range(1, len(df)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]) else fl[i - 1]
        up[i] = (cv[i] >= fl[i]) if up[i - 1] else (cv[i] > fu[i])
        st_[i] = fl[i] if up[i] else fu[i]
    return pd.Series(st_, index=df.index), pd.Series(up, index=df.index)


def analyse(df, rsi_on_ha=RSI_ON_HA):
    ha = heikin_ashi(df)
    st_src = ha if SUPERTREND_ON_HA else df
    _, st_up = supertrend(st_src, ST_ATR, ST_MULT)
    r_close, r_ha = rsi(df["close"], RSI_LEN), rsi(ha["close"], RSI_LEN)
    r = r_ha if rsi_on_ha else r_close
    ema = ha["close"].ewm(span=EMA_LEN, adjust=False).mean()
    return dict(price=float(df.close.iloc[-1]),
                ha_green=bool(ha.close.iloc[-1] > ha.open.iloc[-1]),
                above_ema=bool(ha.close.iloc[-1] > ema.iloc[-1]),
                st_up=bool(st_up.iloc[-1]),
                rsi=float(r.iloc[-1]), rsi_close=float(r_close.iloc[-1]),
                rsi_ha=float(r_ha.iloc[-1]), last_bar=df.index[-1])


def should_buy(x):
    """Same rule as your bot: green HA candle, HA close above EMA 7,
    Supertrend up, RSI below 80."""
    return x["ha_green"] and x["above_ema"] and x["st_up"] and x["rsi"] < RSI_HIGH


def place_buy(dhan, sec_id, qty, dry_run):
    if dry_run:
        return True, "DRY RUN - no real order sent"
    r = dhan.place_order(security_id=sec_id, exchange_segment=dhan.NSE,
                         transaction_type=dhan.BUY, quantity=qty,
                         order_type=dhan.MARKET, product_type=dhan.CNC, price=0)
    ok = isinstance(r, dict) and r.get("status") == "success"
    return ok, str(r)[:300]



# ----------------------------- SAVED SCANS -----------------------------
# The file below is the single source of truth. Edit it on GitHub and the
# dashboard shows the new scans automatically (it is re-read on every run).
SCAN_FILE_NAMES = {"scans.json", "scan.json", "scans.jason", "scan.jason"}


def find_scans_file():
    folder = Path(__file__).parent
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name.lower() in SCAN_FILE_NAMES:
            return f
    return None


def parse_scans(name, raw: bytes) -> dict:
    """.json ({"name": "clause"} or [{"name":..,"clause":..}]) or .csv (name,clause)."""
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = [c.strip().lower() for c in df.columns]
        return {str(r["name"]).strip(): str(r["clause"]).strip() for _, r in df.iterrows()}
    text = raw.decode("utf-8-sig")
    text = re.sub(r",\s*([}\]])", r"\1", text)          # forgive trailing commas
    data = json.loads(text, strict=False)                 # forgive line breaks inside clauses
    if isinstance(data, dict):
        return {str(k).strip(): str(v).strip() for k, v in data.items()}
    return {str(d["name"]).strip(): str(d["clause"]).strip() for d in data}


def load_file_scans():
    """Returns (scans dict, error text, file name)."""
    f = find_scans_file()
    if f is None:
        return {}, "No scans.json found in the same folder as the app.", None
    try:
        return parse_scans(f.name, f.read_bytes()), "", f.name
    except Exception as e:
        return {}, f"Could not read {f.name}: {e}", f.name


# ----------------------------- UI -----------------------------
st.set_page_config(page_title="Chartink + Dhan Scanner", layout="wide")
ss = st.session_state
ss.setdefault("dhan", None)
ss.setdefault("chartink_df", None)
ss.setdefault("chartink_time", None)
ss.setdefault("checks", None)
ss.setdefault("checks_time", None)
ss.setdefault("orders", [])
ss.setdefault("extra_scans", {})
ss.setdefault("active_name", None)
ss.setdefault("active_clause", None)
ss.setdefault("uploaded_sig", None)

# Re-read the scans file on every run, then add anything uploaded/typed this session
file_scans, scans_err, scans_file = load_file_scans()
ss.scans = {**file_scans, **ss.extra_scans}

# ---- Sidebar: Dhan connection + trade settings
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
            st.rerun()
    st.caption("Credentials stay in memory for this browser session only.")

    st.header("📚 My Chartink scans")
    if scans_err:
        st.error(scans_err)
    else:
        st.success(f"{len(file_scans)} scan(s) loaded from {scans_file}")
    if st.button("🔄 Reload scans file"):
        st.rerun()
    st.caption("To add or change scans: edit scans.json in GitHub. They appear here automatically.")

    with st.expander("Temporary scans (this session only)"):
        up = st.file_uploader("Upload scans (.json or .csv)", type=["json", "csv"])
        if up is not None:
            sig = (up.name, up.size)
            if ss.uploaded_sig != sig:
                try:
                    ss.extra_scans.update(parse_scans(up.name, up.getvalue()))
                    ss.uploaded_sig = sig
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
    if ss.scans:
        st.download_button("⬇️ Download all as scans.json", json.dumps(ss.scans, indent=2),
                           file_name="scans.json", mime="application/json")

    st.header("📊 Candle data source")
    src_label = st.radio("Where to get 2H candles",
                         ["Yahoo Finance (free)", "Dhan Data API (paid plan)"], index=0)
    source = "yahoo" if src_label.startswith("Yahoo") else "dhan"
    rsi_src = st.radio("RSI is calculated on", ["Normal close", "Heikin Ashi close"], index=1,
                       help="TradingView uses the chart's own candles: pick 'Heikin Ashi close' "
                            "if your TradingView chart is set to Heikin Ashi.")
    rsi_on_ha = rsi_src.startswith("Heikin")
    include_live = st.checkbox("Include the running (live) 2H candle", value=False,
                               help="TradingView always includes the candle still forming. "
                                    "Tick this to match it. Leave unticked to use completed candles only.")
    merge_last = st.checkbox("Merge 3:15-3:30 into the 3rd candle", value=True,
                             help="Untick if your TradingView chart shows a separate short 3:15 candle.")

    st.header("⚙️ Trade settings")
    capital = st.number_input("Capital per trade (₹)", min_value=500, value=10000, step=500)
    dry_run = st.checkbox("Dry run (don't send real orders)", value=True)
    if not dry_run:
        st.warning("LIVE MODE: Buy buttons will place real CNC market orders on Dhan.")

st.title("📈 Chartink Scanner + Dhan Buy Panel")

# ---- Section 1: Chartink scan
st.subheader("1️⃣ Chartink scan")
status_ph = st.empty()          # progress messages appear here


def run_checks():
    """Check the buy conditions for every stock in the current scan list."""
    if ss.dhan is None or ss.chartink_df is None or ss.chartink_df.empty:
        ss.checks = None
        return
    ids = load_security_ids()
    syms = ss.chartink_df["nsecode"].astype(str).tolist()
    rows, bar = [], status_ph.progress(0.0, text="Checking buy conditions...")
    for i, sym in enumerate(syms, 1):
        row = {"Stock": sym, "Price": None, "RSI": None, "HA green": None,
               "Above EMA7": None, "Supertrend up": None, "RSI (close)": None,
               "RSI (HA)": None, "Last candle": None, "Signal": "NO DATA", "Note": ""}
        try:
            if sym in ids:
                d2, why = fetch_2h(ss.dhan, ids[sym], sym, source, include_live, merge_last)
                if d2 is None:
                    row["Note"] = why
                else:
                    x = analyse(d2, rsi_on_ha)
                    row.update({"Price": round(x["price"], 2), "RSI": round(x["rsi"], 1),
                                "HA green": x["ha_green"], "Above EMA7": x["above_ema"],
                                "Supertrend up": x["st_up"],
                                "RSI (close)": round(x["rsi_close"], 2),
                                "RSI (HA)": round(x["rsi_ha"], 2),
                                "Last candle": f"{x['last_bar']:%d-%b %H:%M}",
                                "Signal": "BUY" if should_buy(x) else "WAIT"})
                time.sleep(SCAN_PAUSE)
            else:
                row["Signal"] = "NOT ON DHAN"
        except Exception as e:
            row["Signal"] = "ERR"
            row["Note"] = str(e)[:150]
        rows.append(row)
        bar.progress(i / len(syms), text=f"Checking {sym} ({i}/{len(syms)})")
    status_ph.empty()
    ss.checks = pd.DataFrame(rows)
    ss.checks_time = dt.datetime.now()


def do_scan(clause_text, name):
    """Scan Chartink AND re-check the buy conditions (both sections in one go)."""
    try:
        with st.spinner(f"Scanning: {name} ..."):
            ss.chartink_df = run_chartink_scan(clause_text.strip())
            ss.chartink_time = dt.datetime.now()
            ss.active_name, ss.active_clause = name, clause_text
    except Exception as e:
        st.error(f"Scan failed: {e}")
        return
    ss.checks = None
    run_checks()


tab_saved, tab_custom = st.tabs(["📚 My scans", "✍️ Custom clause"])
with tab_saved:
    if not ss.scans:
        st.info("No scans found. Add them to scans.json in your GitHub repo (see the sidebar for details).")
    else:
        st.caption("Click a scan name to fetch its stocks and check the buy conditions.")
        names = list(ss.scans)
        per_row = 4
        for i in range(0, len(names), per_row):
            cols = st.columns(per_row)
            for col, nm in zip(cols, names[i:i + per_row]):
                if col.button(nm, key=f"scan_{nm}", use_container_width=True,
                              type="primary" if nm == ss.active_name else "secondary"):
                    do_scan(ss.scans[nm], nm)
with tab_custom:
    custom = st.text_area("Scan clause", value=DEFAULT_CLAUSE, height=140)
    if st.button("🔴 Live Scan", type="primary"):
        do_scan(custom, "Custom clause")

r1, r2, r3 = st.columns([1.2, 1.2, 2])
if r1.button("🔄 Refresh both sections", disabled=not ss.active_clause):
    do_scan(ss.active_clause, ss.active_name)
auto = r2.checkbox("Auto-refresh both")
interval = r3.slider("Refresh every (seconds)", 30, 600, 60, step=30, disabled=not auto)

if ss.chartink_df is not None:
    df1 = ss.chartink_df
    st.caption(f"Scan: **{ss.active_name}**  |  Last scan: {ss.chartink_time:%d-%b-%Y %H:%M:%S}  |  Matches: {len(df1)}")
    if df1.empty:
        st.info("No stocks matched right now.")
    else:
        st.dataframe(df1, use_container_width=True)

# ---- Section 2: Buy-condition check + Buy buttons
st.divider()
st.subheader("2️⃣ Buy conditions check (Dhan data)")
st.caption("Rule: 2H Heikin Ashi candle green  •  HA close above EMA 7  •  "
           "Supertrend (10,3) up  •  RSI(14) below 80")

have_stocks = ss.chartink_df is not None and not ss.chartink_df.empty
if ss.dhan is None:
    st.info("Connect Dhan from the sidebar. Buy conditions are then checked automatically after every scan.")
elif not have_stocks:
    st.info("No stocks to check yet. Click a scan first.")
else:
    if ss.checks is None:          # e.g. Dhan was connected after the scan
        run_checks()

    if ss.checks is not None:
        chk = ss.checks
        buys = chk[chk["Signal"] == "BUY"]
        st.caption(f"Checked at {ss.checks_time:%H:%M:%S}  |  BUY signals: {len(buys)} of {len(chk)}")
        notes = chk.loc[chk["Note"].astype(str).str.len() > 0, "Note"]
        if not notes.empty:
            st.error("Dhan returned an error for some stocks. Full message (first one):")
            st.code(str(notes.iloc[0]), language="text")
        st.dataframe(chk, use_container_width=True, hide_index=True,
                     column_config={"Note": st.column_config.TextColumn("Note", width="large")})

        if buys.empty:
            st.info("No stock satisfies all buy conditions right now.")
        else:
            st.markdown("#### 🟢 Stocks ready to buy")
            ids = load_security_ids()
            for _, r in buys.iterrows():
                sym, price = r["Stock"], r["Price"]
                qty = int(capital // price) if price else 0
                a, b, c, d = st.columns([2, 2, 2, 1])
                a.markdown(f"**{sym}**  \nPrice ₹{price}")
                b.markdown(f"Qty: **{qty}**  \nApprox ₹{qty * price:,.0f}")
                c.markdown(f"RSI {r['RSI']}")
                if d.button("BUY", key=f"buy_{sym}", disabled=qty < 1):
                    ok, msg = place_buy(ss.dhan, ids[sym], qty, dry_run)
                    ss.orders.append({"Time": f"{dt.datetime.now():%H:%M:%S}", "Stock": sym,
                                      "Qty": qty, "Mode": "DRY RUN" if dry_run else "LIVE",
                                      "Result": "OK" if ok else "FAILED", "Response": msg})
                    (st.success if ok else st.error)(f"{sym}: {msg}")

if ss.orders:
    st.divider()
    st.subheader("🧾 Order log (this session)")
    st.dataframe(pd.DataFrame(ss.orders), use_container_width=True, hide_index=True)

st.caption("For information only, not investment advice. Verify each stock on the chart before trading.")

# Auto-refresh of the Chartink scan (kept at the end so the page renders first)
if auto and ss.active_clause:
    time.sleep(interval)
    do_scan(ss.active_clause, ss.active_name)
    st.rerun()
