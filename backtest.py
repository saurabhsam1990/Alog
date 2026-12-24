"""
backtest.py - replays a strategy's signals over past candles.

Rules (kept simple and stated on screen so the numbers are not over-trusted):
  * A signal is read at the CLOSE of a candle; the trade starts at the OPEN of the next candle.
  * The trade ends at the open of the candle after the signal turns off (some rule fails).
  * No brokerage, taxes or slippage. SELL strategies profit when price falls.
  * Only closed trades are counted in the statistics; a still-running trade is listed as "open".
"""
import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 10)


def run_backtest(df, signal, direction="buy"):
    """df: base candles. signal: bool Series (same index). Returns (trades DataFrame, forward-return DataFrame)."""
    sig = signal.reindex(df.index).fillna(False).values.astype(bool)
    o, c, idx, n = df.open.values, df.close.values, df.index, len(df)
    sign = 1 if direction == "buy" else -1
    trades, starts, k = [], [], 0
    while k < n:
        if sig[k] and (k == 0 or not sig[k - 1]):
            starts.append(k)
            entry_i = k + 1
            if entry_i >= n:                                  # signal on the very last candle: not entered yet
                break
            j = k + 1
            while j < n and sig[j]:
                j += 1                                        # first candle whose close has the signal OFF
            exit_i = j + 1
            closed = j < n and exit_i < n
            ep = o[entry_i]
            xp = o[exit_i] if closed else c[-1]
            trades.append({"Signal candle": idx[k], "Entry time": idx[entry_i], "Entry price": ep,
                           "Exit time": idx[exit_i] if closed else idx[-1], "Exit price": xp,
                           "Return %": sign * (xp - ep) / ep * 100,
                           "Candles held": (exit_i if closed else n - 1) - entry_i + (0 if closed else 1),
                           "Status": "closed" if closed else "open"})
            k = j
        else:
            k += 1
    fwd = []
    for h in HORIZONS:
        rets = [sign * (c[s + h] - o[s + 1]) / o[s + 1] * 100 for s in starts if s + h < n]
        fwd.append({"Hold (candles)": h, "Signals": len(rets),
                    "Avg return %": float(np.mean(rets)) if rets else np.nan,
                    "Win rate %": float(np.mean([r > 0 for r in rets]) * 100) if rets else np.nan})
    return pd.DataFrame(trades), pd.DataFrame(fwd)


def summarize(trades):
    """Statistics over CLOSED trades."""
    closed = trades[trades["Status"] == "closed"].sort_values("Exit time") if len(trades) else trades
    if closed is None or closed.empty:
        return {"Trades": 0}
    r = closed["Return %"].values
    wins, losses = r[r > 0], r[r <= 0]
    equity = np.cumprod(1 + r / 100)
    peak = np.maximum.accumulate(equity)
    return {"Trades": len(r), "Win rate %": float((r > 0).mean() * 100), "Avg return %": float(r.mean()),
            "Best %": float(r.max()), "Worst %": float(r.min()),
            "Profit factor": float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf"),
            "Total return %": float((equity[-1] - 1) * 100),
            "Max drawdown %": float(((equity / peak) - 1).min() * 100),
            "Avg candles held": float(closed["Candles held"].mean())}


def equity_curve(trades):
    closed = trades[trades["Status"] == "closed"].sort_values("Exit time") if len(trades) else trades
    if closed is None or closed.empty:
        return pd.Series(dtype=float)
    return pd.Series(np.cumprod(1 + closed["Return %"].values / 100) * 100, index=closed["Exit time"].values)
