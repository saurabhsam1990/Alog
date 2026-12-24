"""
strategy_chart.py - draws a candlestick chart with the indicators used by a strategy.
Candles follow the strategy (Heikin Ashi or normal); every rule on the shown timeframe
adds its indicator (EMAs, Supertrend in green/red, RSI, MACD, ADX, ATR, volume).
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from strategy_engine import adx, atr, ema, heikin_ashi, macd, norm_candle, rsi, sma, supertrend

UP, DOWN = "#26a69a", "#ef5350"
LINES = ["#2962ff", "#ff9800", "#9c27b0", "#00acc1", "#795548", "#e91e63"]


def _panel_key(r):
    t = r["type"]
    if t == "rsi":
        return ("rsi", r.get("length", 14), r.get("source"))
    if t == "macd":
        return ("macd", r.get("fast", 12), r.get("slow", 26), r.get("signal", 9), r.get("source"))
    if t == "adx":
        return ("adx", r.get("length", 14))
    if t == "atr":
        return ("atr", r.get("length", 14))
    if t == "volume":
        return ("volume",)
    return None


def build_chart(df, strategy, tf, title, bars=120, signals=None, trades=None):
    base = strategy.get("timeframe", "2h")
    cd = norm_candle(strategy.get("candle", "heikin_ashi"))
    sets = {"normal": df, "heikin_ashi": heikin_ashi(df)}
    rules = [r for r in strategy["rules"] if r.get("enabled", True) is not False and r.get("timeframe", base) == tf]
    n = min(int(bars), len(df))
    fmt = "%d-%b-%y" if tf == "1d" else "%d-%b %H:%M"
    x = [t.strftime(fmt) for t in df.index[-n:]]
    src = lambda r: sets[norm_candle(r.get("source", cd))]

    panels, seen = [], set()
    for r in rules:
        k = _panel_key(r)
        if k and k not in seen:
            seen.add(k)
            panels.append(r)
    heights = [0.55] + [0.45 / len(panels)] * len(panels) if panels else [1.0]
    fig = make_subplots(rows=1 + len(panels), cols=1, shared_xaxes=True,
                        vertical_spacing=0.03, row_heights=heights)

    # ---- price candles (Heikin Ashi or normal, as the strategy says)
    p = sets[cd].iloc[-n:]
    fig.add_trace(go.Candlestick(x=x, open=p.open, high=p.high, low=p.low, close=p.close,
                                 name="Heikin Ashi" if cd == "heikin_ashi" else "Candles",
                                 increasing_line_color=UP, decreasing_line_color=DOWN,
                                 increasing_fillcolor=UP, decreasing_fillcolor=DOWN), row=1, col=1)

    # ---- signal markers (only on the strategy's own timeframe)
    if signals is not None and tf == base:
        sg = signals.reindex(df.index).fillna(False).astype(bool)
        starts = (sg & ~sg.shift(fill_value=False)).iloc[-n:].values
        buy = strategy.get("direction", "buy") == "buy"
        pad = (p.high.max() - p.low.min()) * 0.04
        pts = [(x[i], (p.low.iloc[i] - pad) if buy else (p.high.iloc[i] + pad)) for i in range(n) if starts[i]]
        if pts:
            fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="markers",
                                     name=f"{'BUY' if buy else 'SELL'} signal",
                                     marker=dict(symbol="triangle-up" if buy else "triangle-down", size=12,
                                                 color=UP if buy else DOWN, line=dict(width=1, color="white"))),
                          row=1, col=1)
        if trades is not None and len(trades):
            pos = {lab: i for i, lab in enumerate(x)}
            ex = [(t.strftime(fmt), px) for t, px, st_ in zip(trades["Exit time"], trades["Exit price"], trades["Status"])
                  if st_ == "closed" and t.strftime(fmt) in pos]
            if ex:
                fig.add_trace(go.Scatter(x=[a for a, _ in ex], y=[b for _, b in ex], mode="markers", name="Trade exit",
                                         marker=dict(symbol="x", size=9, color="#546e7a")), row=1, col=1)

    # ---- overlays on the price panel
    ci = 0

    def line(row, s, name, color=None, dash=None, width=1.6):
        nonlocal ci
        color = color or LINES[ci % len(LINES)]
        ci += 1
        fig.add_trace(go.Scatter(x=x, y=s.iloc[-n:], mode="lines", name=name,
                                 line=dict(color=color, width=width, dash=dash)), row=row, col=1)

    for r in rules:
        t, d = r["type"], src(r)
        if t in ("ema", "sma"):
            L = int(r["length"])
            line(1, (ema if t == "ema" else sma)(d.close, L), f"{t.upper()}{L}")
        elif t == "ema_cross":
            line(1, ema(d.close, int(r["fast"])), f"EMA{r['fast']}")
            line(1, ema(d.close, int(r["slow"])), f"EMA{r['slow']}")
        elif t == "ema_stack":
            for L in r.get("periods", [5, 15, 50]):
                line(1, ema(d.close, int(L)), f"EMA{int(L)}")
        elif t == "supertrend":
            a_, m_ = int(r.get("atr", 10)), float(r.get("multiplier", 3))
            m_txt = f"{m_:g}"
            ln, up = supertrend(d, a_, m_)
            for s_, nm, col in ((ln.where(up), f"Supertrend({a_},{m_txt}) up", UP),
                                (ln.where(~up), f"Supertrend({a_},{m_txt}) down", DOWN)):
                fig.add_trace(go.Scatter(x=x, y=s_.iloc[-n:], mode="lines", name=nm, connectgaps=False,
                                         line=dict(color=col, width=2)), row=1, col=1)
        elif t == "st_line":
            ln, up = supertrend(d, int(r.get("atr", 10)), float(r.get("multiplier", 3)))
            colour = r.get("line", "red")
            seen_ = (ln.where(~up) if colour == "red" else ln.where(up)).dropna()
            if not seen_.empty:
                fig.add_hline(y=float(seen_.iloc[-1]), line_dash="dash", line_color=DOWN if colour == "red" else UP,
                              annotation_text=f"last {colour} line {seen_.iloc[-1]:.2f}", row=1, col=1)

    # ---- indicator panels underneath
    for i, r in enumerate(panels, start=2):
        t, d = r["type"], src(r)
        if t == "rsi":
            L = int(r.get("length", 14))
            line(i, rsi(d.close, L), f"RSI({L})", "#7e57c2")
            for key in ("min", "max"):
                if r.get(key) is not None:
                    fig.add_hline(y=r[key], line_dash="dot", line_color="gray", row=i, col=1)
            fig.update_yaxes(range=[0, 100], row=i, col=1)
        elif t == "macd":
            f_, s_, g_ = int(r.get("fast", 12)), int(r.get("slow", 26)), int(r.get("signal", 9))
            m, sg = macd(d.close, f_, s_, g_)
            hist = (m - sg).iloc[-n:]
            fig.add_trace(go.Bar(x=x, y=hist, name=f"MACD hist {f_},{s_},{g_}",
                                 marker_color=[UP if v >= 0 else DOWN for v in hist]), row=i, col=1)
            line(i, m, f"MACD({f_},{s_},{g_})", "#2962ff")
            line(i, sg, f"Signal({f_},{s_},{g_})", "#ff9800")
        elif t == "adx":
            L = int(r.get("length", 14))
            a_, pdi, mdi = adx(d, L)
            line(i, a_, f"ADX({L})", "#212121", width=2)
            line(i, pdi, "+DI", UP, width=1)
            line(i, mdi, "-DI", DOWN, width=1)
            if r.get("min") is not None:
                fig.add_hline(y=r["min"], line_dash="dot", line_color="gray", row=i, col=1)
        elif t == "atr":
            L = int(r.get("length", 14))
            line(i, atr(d, L), f"ATR({L})", "#00897b")
        elif t == "volume":
            v = sets["normal"].iloc[-n:]
            fig.add_trace(go.Bar(x=x, y=v.volume, name="Volume",
                                 marker_color=[UP if c >= o else DOWN for o, c in zip(v.open, v.close)]), row=i, col=1)
            if r.get("min_multiple") is not None:
                avg = sets["normal"].volume.shift(1).rolling(int(r.get("avg_length", 20))).mean()
                line(i, avg, f"avg{r.get('avg_length', 20)}", "#ff9800")

    fig.update_xaxes(type="category", nticks=10, tickangle=-45, rangeslider_visible=False)
    fig.update_layout(title=f"{title} - {tf} ({'Heikin Ashi' if cd == 'heikin_ashi' else 'normal'} candles)",
                      height=430 + 170 * len(panels), margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=1.04, x=0), hovermode="x unified")
    return fig
