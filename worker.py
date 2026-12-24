"""
worker.py - scans, tracks and alerts ALL DAY without a browser.

Every few minutes while the market is open it:
  1. runs your Chartink scans (scans.json) and adds new stocks to the shared tracked list,
  2. checks the strategy for every tracked stock (and the commodity list),
  3. sends a Telegram / SMS alert when something starts signalling,
  4. writes a heartbeat so the dashboard can show that the worker is alive.
Outside trading hours (weekends, holidays in holidays.json) it just sleeps.

Run:   python worker.py                 (keeps running)
       python worker.py --once          (one cycle, then exit)
       python worker.py --once --force  (ignore market hours - for testing)
       python worker.py --test-alert    (send a test message and exit)

Settings: worker_config.json.  Secrets (environment variables, never in GitHub):
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, TWILIO_*, ALERT_PHONE   (alerts)
  GSHEET_ID, GCP_SERVICE_ACCOUNT_JSON or GCP_SERVICE_ACCOUNT_FILE (shared Google Sheet; optional)
"""
import argparse
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from market_hours import describe, is_active, load_holidays
from notifier import SECRET_KEYS, configured_channels, send_all
from storage import store_from_env
from strategy_engine import (TIMEFRAMES, base_minutes, evaluate_strategy, find_data_file,
                             lenient_json_loads, load_strategies, now_ist, required_timeframes,
                             to_timeframe)

FOLDER = Path(__file__).parent
SCREENER_URL = "https://chartink.com/screener/"
PROCESS_URL = "https://chartink.com/screener/process"
DEFAULT_COMMODITIES = {
    "Crude Oil": {"mcx": "CRUDEOIL", "yahoo": "CL=F"}, "Gold": {"mcx": "GOLD", "yahoo": "GC=F"},
    "Silver": {"mcx": "SILVER", "yahoo": "SI=F"}, "Natural Gas": {"mcx": "NATURALGAS", "yahoo": "NG=F"},
    "Copper": {"mcx": "COPPER", "yahoo": "HG=F"}}
DEFAULT_CONFIG = {"scan_interval_minutes": 10, "grace_minutes": 10, "mcx_close": "23:30", "alerts": True,
                  "stock": {"enabled": True, "scans": [], "strategy": ""},
                  "commodity": {"enabled": True, "strategy": "", "items": []}}


def log(msg):
    print(f"[{now_ist():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------ files
def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        user = json.loads((FOLDER / "worker_config.json").read_text(encoding="utf-8"))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    except FileNotFoundError:
        pass
    except Exception as e:
        log(f"worker_config.json problem, using defaults: {e}")
    return cfg


def _read(stems):
    f = find_data_file(FOLDER, stems)
    return None if f is None else f.read_bytes()


def load_scans():
    raw = _read(["scans", "scan"])
    data = lenient_json_loads(raw) if raw else {}
    return {str(k).strip(): str(v).strip() for k, v in data.items()} if isinstance(data, dict) else {}


def load_strats():
    raw = _read(["strategies", "strategy", "stratergies", "stratergy"])
    if not raw:
        return {}
    good, errors = load_strategies(raw)
    for e in errors:
        log(f"strategy problem: {e}")
    return good


def load_commodities():
    raw = _read(["commodities", "commodity"])
    try:
        return {k: v for k, v in lenient_json_loads(raw).items() if isinstance(v, dict)} if raw else DEFAULT_COMMODITIES
    except Exception:
        return DEFAULT_COMMODITIES


# ------------------------------------------------------------------ data
def run_chartink_scan(clause):
    with requests.Session() as s:
        s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
        r = s.get(SCREENER_URL, timeout=20)
        r.raise_for_status()
        tag = BeautifulSoup(r.text, "html.parser").find("meta", {"name": "csrf-token"})
        if tag is None:
            raise RuntimeError("Chartink: CSRF token not found")
        resp = s.post(PROCESS_URL, headers={"x-csrf-token": tag["content"], "Referer": SCREENER_URL},
                      data={"scan_clause": clause}, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    return pd.DataFrame(payload.get("data", []))


_CACHE = {}


def yahoo_raw(ticker, base):
    hit = _CACHE.get((ticker, base))
    if hit and time.time() - hit[0] < 45:
        return hit[1]
    import yfinance as yf
    interval = {5: "5m", 15: "15m", 60: "60m", 1440: "1d"}[base]
    raw = yf.download(ticker, period="5y" if base == 1440 else "60d", interval=interval,
                      progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    idx = raw.index
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=5, minutes=30)
    raw.index = idx
    raw = raw[["open", "high", "low", "close", "volume"]]
    _CACHE[(ticker, base)] = (time.time(), raw)
    return raw


def check_one(item, strategy, action, session, merge_last):
    row = {"label": item["label"], "price": None, "signal": "NO DATA", "note": ""}
    try:
        frames = {}
        for tf in required_timeframes(strategy):
            tf_min = TIMEFRAMES[tf]
            df, why = to_timeframe(yahoo_raw(item["ticker"], base_minutes(tf_min)), tf_min, False,
                                   merge_last, now_ist(), session)
            if df is None:
                raise RuntimeError(f"{tf}: {why}")
            frames[tf] = df
        res = evaluate_strategy(frames, strategy)
        row["price"] = round(res["price"], 2)
        row["signal"] = action if res["signal_ok"] else "WAIT"
    except Exception as e:
        row["signal"], row["note"] = "ERR", str(e)[:120]
    return row


def check_many(items, strategy, session, merge_last):
    action = strategy.get("direction", "buy").upper()
    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(lambda it: check_one(it, strategy, action, session, merge_last), items))


# ------------------------------------------------------------------ tracking + alerts
def add_tracked(store, scan_name, df):
    if df.empty or "nsecode" not in df.columns:
        return 0
    stamp, new = f"{now_ist():%Y-%m-%d %H:%M}", [0]

    def edit(t):
        for _, r in df.iterrows():
            sym = str(r["nsecode"]).strip()
            if not sym:
                continue
            e = t.get(sym)
            if e is None:
                try:
                    price = float(r.get("close"))
                except Exception:
                    price = None
                t[sym] = {"name": str(r.get("name", "")), "added": stamp, "scans": [scan_name],
                          "price_added": price, "last_in_scan": stamp}
                new[0] += 1
            else:
                e["last_in_scan"] = stamp
                if scan_name not in e.setdefault("scans", []):
                    e["scans"].append(scan_name)
    store.update("tracked", edit)
    return new[0]


def process_alerts(store, rows, strategy_name, action, market, cfg):
    """One message per check for items that have JUST started signalling (same memory as the dashboard)."""
    fresh = []

    def edit(state):
        for r in rows:
            key, cur = f"{market}|{strategy_name}|{r['label']}", r["signal"]
            if cur == action and state.get(key) != action:
                fresh.append(f"{r['label']} {r['price']}")
            if cur in (action, "WAIT"):
                state[key] = cur
    store.update("alert_state", edit)
    if not fresh or not cfg.get("alerts", True):
        return fresh
    text = (f"{action} signal - {strategy_name}: " + ", ".join(fresh[:12]) +
            (f" +{len(fresh) - 12} more" if len(fresh) > 12 else "") + f" ({now_ist():%d-%b %H:%M} IST)")
    for ch, ok, msg in send_all({k: os.environ[k] for k in SECRET_KEYS if os.environ.get(k)}, text):
        log(f"alert via {ch}: {'sent' if ok else 'FAILED - ' + msg}")
    return fresh


# ------------------------------------------------------------------ cycles
def stock_cycle(store, cfg, scans, strategies):
    sc = cfg["stock"]
    name = sc.get("strategy") or next((n for n, s in strategies.items() if s.get("market", "equity") == "equity"), "")
    strat = strategies.get(name)
    if strat is None:
        return "no stock strategy found"
    added, tried, failed = 0, 0, 0
    for scan_name in (sc.get("scans") or list(scans)):
        clause = scans.get(scan_name)
        if not clause:
            log(f"scan '{scan_name}' is not in scans.json")
            continue
        tried += 1
        try:
            added += add_tracked(store, scan_name, run_chartink_scan(clause))
        except Exception as e:
            failed += 1
            log(f"Chartink scan '{scan_name}' failed: {e}")
    HEALTH.report("chartink", tried > 0 and failed == tried, "Chartink scans are failing (site down or blocking this server?)", cfg)
    tracked = store.load("tracked")
    rows = check_many([{"label": s, "ticker": f"{s}.NS"} for s in tracked], strat, "nse", True)
    action = strat.get("direction", "buy").upper()
    errs = sum(r["signal"] in ("ERR", "NO DATA") for r in rows)
    HEALTH.report("stock_data", bool(rows) and errs == len(rows), "no price data for any tracked stock (Yahoo problem?)", cfg)
    if rows and errs < len(rows):
        fresh = process_alerts(store, rows, name, action, "stock", cfg)
        save_latest(store, "stock", rows)
    else:
        fresh = []
    now_sig = sum(r["signal"] == action for r in rows)
    return f"stocks: {len(tracked)} tracked (+{added} new), {now_sig} {action}, {len(fresh)} alerted, {errs} no data"


def commodity_cycle(store, cfg, strategies):
    cc = cfg["commodity"]
    name = cc.get("strategy") or next((n for n, s in strategies.items() if s.get("market") == "commodity"), "")
    strat = strategies.get(name)
    if strat is None:
        return "no commodity strategy found"
    com = load_commodities()
    wanted = cc.get("items") or list(com)
    rows = check_many([{"label": n, "ticker": com[n]["yahoo"]} for n in wanted if n in com], strat, "global", False)
    action = strat.get("direction", "sell").upper()
    bad = bool(rows) and all(r["signal"] in ("ERR", "NO DATA") for r in rows)
    HEALTH.report("commodity_data", bad, "no price data for any commodity (Yahoo problem?)", cfg)
    fresh = []
    if rows and not bad:
        fresh = process_alerts(store, rows, name, action, "commodity", cfg)
        save_latest(store, "commodity", rows)
    return f"commodities: {len(rows)} checked, {sum(r['signal'] == action for r in rows)} {action}, {len(fresh)} alerted"


def save_latest(store, market, rows):
    """Newest signal per item, so the dashboard tiles can show them without recomputing."""
    stamp = f"{now_ist():%H:%M}"

    def edit(d):
        for k in [k for k in d if k.startswith(market + "|")]:
            del d[k]
        for r in rows:
            d[f"{market}|{r['label']}"] = {"signal": r["signal"], "price": r["price"], "time": stamp}
    try:
        store.update("latest", edit)
    except Exception as e:
        log(f"could not save latest signals: {e}")


class Health:
    """Sends ONE warning when something keeps failing (3 cycles in a row) and ONE message when it recovers."""

    NAMES = {"chartink": "Chartink scans", "stock_data": "stock price data", "commodity_data": "commodity price data"}

    def __init__(self):
        self.fails, self.flagged = {}, set()

    def report(self, key, bad, problem, cfg):
        if not bad:
            self.fails[key] = 0
            if key in self.flagged:
                self.flagged.discard(key)
                self._send(f"✅ Back to normal: {self.NAMES.get(key, key)}", cfg)
            return
        self.fails[key] = self.fails.get(key, 0) + 1
        if self.fails[key] >= 3 and key not in self.flagged:
            self.flagged.add(key)
            self._send(f"⚠️ Worker problem: {problem} (failed {self.fails[key]} checks in a row)", cfg)

    @staticmethod
    def _send(text, cfg):
        log(text)
        if cfg.get("alerts", True):
            env = {k: os.environ[k] for k in SECRET_KEYS if os.environ.get(k)}
            for ch, ok, msg in send_all(env, f"{text} ({now_ist():%d-%b %H:%M} IST)"):
                log(f"health alert via {ch}: {'sent' if ok else 'FAILED - ' + msg}")


HEALTH = Health()


def heartbeat(store, status, summary):
    def edit(d):
        d.update({"time": f"{now_ist():%Y-%m-%d %H:%M:%S}", "status": status, "summary": summary})
    try:
        store.update("heartbeat", edit)
    except Exception as e:
        log(f"heartbeat failed: {e}")


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore market hours (testing)")
    ap.add_argument("--test-alert", action="store_true")
    args = ap.parse_args()

    if args.test_alert:
        env = {k: os.environ[k] for k in SECRET_KEYS if os.environ.get(k)}
        print("channels:", configured_channels(env) or "none configured")
        for ch, ok, msg in send_all(env, f"Test alert from the worker ({now_ist():%H:%M} IST)"):
            print(ch, "OK" if ok else "FAILED", msg)
        return

    store = store_from_env(FOLDER)
    log(f"worker started. Storage: {store.kind}")
    while True:
        started = time.time()
        cfg = load_config()
        holidays = load_holidays(FOLDER / "holidays.json")
        now = now_ist()
        grace = int(cfg["grace_minutes"])
        parts, active = [], False
        try:
            scans, strategies = load_scans(), load_strats()
            for market, key in (("nse", "stock"), ("mcx", "commodity")):
                if not cfg[key].get("enabled", True):
                    continue
                if args.force or is_active(market, now, holidays, grace, cfg["mcx_close"] if market == "mcx" else None):
                    active = True
                    try:
                        parts.append(stock_cycle(store, cfg, scans, strategies) if key == "stock"
                                     else commodity_cycle(store, cfg, strategies))
                    except Exception:
                        log("cycle error:\n" + traceback.format_exc())
                        parts.append(f"{key}: error (see log)")
                else:
                    parts.append(f"{key}: idle ({describe(market, now, holidays)})")
        except Exception:
            log("error:\n" + traceback.format_exc())
            parts.append("error (see log)")
        summary = " | ".join(parts)
        log(summary)
        heartbeat(store, "scanning" if active else "idle", summary)
        if args.once:
            break
        wait = max(60, int(cfg["scan_interval_minutes"]) * 60 - (time.time() - started)) if active else 300
        time.sleep(wait)


if __name__ == "__main__":
    main()
