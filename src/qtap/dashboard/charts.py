"""Plotly chart builders for the dashboard.

Conventions: categorical colours in a fixed slot order, validated for colour-vision
deficiency on both light and dark surfaces. Colour follows the entity, never its
rank. One y-axis per chart (indicators get their own panel), 2px lines and
unified hover. Every multi-series chart has a legend, and the dashboard shows a
table view next to it.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# validated reference palette: (light, dark) steps per slot
SERIES = [("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"),
          ("#eda100", "#c98500"), ("#e87ba4", "#d55181"), ("#008300", "#008300"),
          ("#4a3aa7", "#9085e9"), ("#e34948", "#e66767")]
NEUTRAL = ("#8a8984", "#8a8984")
DIVERGING_MID = ("#f0efec", "#383835")
STATUS = {"high": "#d03b3b", "medium": "#ec835a", "low": "#fab219", "ok": "#0ca30c"}


def colour(slot: int, dark=False) -> str:
    return SERIES[slot % len(SERIES)][int(dark)]


def _layout(fig, title=None, y_title=None, height=360, percent=False, log=False):
    fig.update_layout(
        # title pinned to the top edge, legend in its own row between title and plot
        title=dict(text=title, x=0, y=1, yref="container", yanchor="top", pad=dict(t=8),
                   font=dict(size=14)) if title else None,
        height=height, margin=dict(l=10, r=10, t=76 if title else 36, b=10),
        hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0,
                                                traceorder="normal"),
        xaxis=dict(showgrid=False), yaxis=dict(title=y_title, gridcolor="rgba(128,128,128,0.15)", zeroline=False),
    )
    if percent:
        fig.update_yaxes(tickformat=".0%")
    if log:
        fig.update_yaxes(type="log")
    return fig


def lines(series: dict, title=None, y_title=None, dark=False, percent=False, log=False, slots=None,
          height=360):
    """``series``: name -> {'dates': [...], 'values': [...]} or a pandas Series.

    ``slots`` pins each name to a palette slot so colours stay stable across filters.
    """
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        x, y = (s.index, s.values) if isinstance(s, pd.Series) else (s["dates"], s["values"])
        slot = (slots or {}).get(name, i)
        c = NEUTRAL[int(dark)] if slot is None else colour(slot, dark)
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(width=2, color=c),
                                 hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>" if percent else None))
    return _layout(fig, title, y_title, height, percent, log)


def price_with_indicators(df: pd.DataFrame, title=None, dark=False):
    fig = go.Figure()
    if {"BB_Upper", "BB_Lower"}.issubset(df.columns):
        band = colour(0, dark)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], line=dict(width=0), fill="tonexty",
                                 fillcolor=_alpha(band, 0.12), name="Bollinger band (20, 2σ)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close", line=dict(width=2, color=colour(0, dark))))
    for slot, col, label in ((1, "SMA_50", "SMA 50"), (2, "SMA_200", "SMA 200")):
        if col in df and df[col].notna().any():
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=label, line=dict(width=1.5, color=colour(slot, dark))))
    return _layout(fig, title, "Price", 420)


def rsi_panel(df, dark=False):
    fig = go.Figure(go.Scatter(x=df.index, y=df["RSI"], name="RSI (14)", line=dict(width=2, color=colour(0, dark))))
    for level in (30, 70):
        fig.add_hline(y=level, line=dict(width=1, dash="dot", color=NEUTRAL[int(dark)]),
                      annotation_text=str(level), annotation_position="right")
    fig.update_yaxes(range=[0, 100])
    return _layout(fig, "RSI (14), Wilder", None, 220)


def macd_panel(df, dark=False):
    fig = go.Figure()
    hist = df["Histogram"]
    fig.add_trace(go.Bar(x=df.index, y=hist, name="Histogram", marker_color=np.where(
        hist >= 0, colour(2, dark), colour(1, dark)), marker_line_width=0, opacity=0.6))
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(width=2, color=colour(0, dark))))
    fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal", line=dict(width=1.5, color=colour(3, dark))))
    return _layout(fig, "MACD (12, 26, 9)", None, 240)


def drawdown(points, title="Drawdown", dark=False, slot=0):
    fig = go.Figure(go.Scatter(x=points["dates"], y=points["values"], fill="tozeroy", name="Drawdown",
                               line=dict(width=1.5, color=colour(slot, dark)),
                               fillcolor=_alpha(colour(slot, dark), 0.15), hovertemplate="%{y:.1%}"))
    return _layout(fig, title, None, 240, percent=True)


def bars(values: dict, title=None, percent=False, dark=False, slot=0, horizontal=True):
    s = pd.Series(values, dtype=float).sort_values()
    trace = (go.Bar(x=s.values, y=s.index, orientation="h") if horizontal else go.Bar(x=s.index, y=s.values))
    trace.marker = dict(color=colour(slot, dark), line=dict(width=0))
    trace.hovertemplate = ("%{x:.1%}" if horizontal else "%{y:.1%}") if percent else None
    fig = _layout(go.Figure(trace), title, None, max(220, 28 * len(s) + 60))
    fig.update_layout(hovermode="closest", bargap=0.25)
    if percent:
        fig.update_xaxes(tickformat=".0%") if horizontal else fig.update_yaxes(tickformat=".0%")
    return fig


def correlation_heatmap(corr: pd.DataFrame, dark=False):
    blue, red, mid = colour(0, dark), colour(7, dark), DIVERGING_MID[int(dark)]
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, red], [0.5, mid], [1, blue]], xgap=2, ygap=2,
                               text=np.round(corr.values, 2), texttemplate="%{text}",
                               hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(height=max(300, 40 * len(corr) + 80), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def return_histogram(returns: pd.Series, dark=False):
    r = returns.dropna()
    fig = go.Figure(go.Histogram(x=r, nbinsx=80, histnorm="probability density", name="Daily returns",
                                 marker=dict(color=colour(0, dark), line=dict(width=0)), opacity=0.75))
    x = np.linspace(r.min(), r.max(), 300)
    pdf = np.exp(-0.5 * ((x - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi))
    fig.add_trace(go.Scatter(x=x, y=pdf, name="Normal fit (same mean/std)",
                             line=dict(width=2, color=colour(1, dark))))
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(hovermode="closest")
    return _layout(fig, "Return distribution vs normal", "Density", 320)


def regression_scatter(x: pd.Series, y: pd.Series, alpha: float, beta: float, dark=False):
    fig = go.Figure(go.Scattergl(x=x, y=y, mode="markers", name="Daily returns",
                                 marker=dict(size=4, color=colour(0, dark), opacity=0.35)))
    xs = np.array([x.min(), x.max()])
    fig.add_trace(go.Scatter(x=xs, y=alpha + beta * xs, name=f"Fit: beta {beta:.2f}",
                             line=dict(width=2, color=colour(1, dark))))
    fig.update_xaxes(tickformat=".0%", title="Benchmark return")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(hovermode="closest")
    return _layout(fig, "Market model", "Asset return", 340)


def _alpha(hex_colour: str, a: float) -> str:
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ------------------------------------------------------------------ index options
def _xy(x, y, name):
    """Numeric, equal-length x/y arrays for Plotly, or a clear error naming the series."""
    try:
        xs, ys = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"chart series {name!r} is not numeric ({type(x).__name__}, {type(y).__name__})") from exc
    if len(xs) != len(ys):
        raise ValueError(f"chart series {name!r} has {len(xs)} x values but {len(ys)} y values")
    return xs, ys


def payoff_chart(payoff: dict, breakevens, spot: float, dark=False):
    """P&L in rupees vs underlying at expiry (and before expiry where given)."""
    labels = {"expiry": "At " + payoff.get("expiry_label", "expiry"), "today": "Today (model)",
              "halfway": "Halfway to expiry (model)"}
    fig = go.Figure()
    for slot, (key, values) in enumerate(payoff["curves"].items()):
        xs, ys = _xy(payoff["spot"], values, key)
        fig.add_trace(go.Scatter(x=xs, y=ys, name=labels.get(key, key), mode="lines",
                                 line=dict(width=2.5 if key == "expiry" else 1.5, color=colour(slot, dark),
                                           dash="solid" if key == "expiry" else "dot"),
                                 hovertemplate="spot %{x:,.0f}: ₹%{y:,.0f}<extra>%{fullData.name}</extra>"))
    fig.add_hline(y=0, line=dict(width=1, color=NEUTRAL[int(dark)]))
    fig.add_vline(x=spot, line=dict(width=1, dash="dash", color=NEUTRAL[int(dark)]),
                  annotation_text=f"spot {spot:,.0f}", annotation_position="top left")
    for b in breakevens:
        fig.add_vline(x=b, line=dict(width=1, dash="dot", color=colour(3, dark)),
                      annotation_text=f"BE {b:,.0f}", annotation_position="bottom right")
    fig = _layout(fig, "Strategy P&L by underlying price", "P&L (₹)", 400)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Underlying price")
    return fig


def theta_decay_chart(decay: dict, dark=False):
    xs, ys = _xy(decay["days_to_expiry"], decay["position_value_rupees"], "theta decay")
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines+markers",
                               name="Position P&L", line=dict(width=2, color=colour(0, dark)), marker=dict(size=6),
                               hovertemplate="%{x} days left: ₹%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(width=1, color=NEUTRAL[int(dark)]))
    fig = _layout(fig, "Theta decay: P&L with spot and volatility unchanged", "P&L (₹)", 300)
    fig.update_xaxes(title="Days to expiry", autorange="reversed")
    return fig


def iv_smile_chart(rows: list, spot: float, dark=False):
    fig = go.Figure()
    for slot, side in enumerate(("call", "put")):
        pts = [(r["strike"], r[f"{side}_iv"]) for r in rows if r.get(f"{side}_iv") is not None]
        if pts:
            x, y = zip(*pts)
            fig.add_trace(go.Scatter(x=x, y=y, name=f"{side.title()} IV", mode="lines+markers",
                                     line=dict(width=2, color=colour(slot, dark)), marker=dict(size=6),
                                     hovertemplate="strike %{x:,.0f}: %{y:.1%}<extra>%{fullData.name}</extra>"))
    fig.add_vline(x=spot, line=dict(width=1, dash="dash", color=NEUTRAL[int(dark)]),
                  annotation_text="spot", annotation_position="top left")
    fig = _layout(fig, "Implied volatility by strike", None, 320, percent=True)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Strike")
    return fig


# ------------------------------------------------------------------ moving-average lab
def ma_signal_chart(price: dict, moving_averages: dict, signals: list, title: str, price_label="Price", dark=False):
    """Price with its moving averages and BUY/SELL markers on the decision bars."""
    fig = go.Figure(go.Scatter(x=price["dates"], y=price["values"], name=price_label, mode="lines",
                               line=dict(width=1.5, color=NEUTRAL[int(dark)])))
    for slot, (name, pts) in enumerate(moving_averages.items()):
        fig.add_trace(go.Scatter(x=pts["dates"], y=pts["values"], name=name, mode="lines",
                                 line=dict(width=2, color=colour(slot, dark))))
    lookup = dict(zip(price["dates"], price["values"]))
    for action, symbol, slot in (("BUY", "triangle-up", 2), ("SELL", "triangle-down", 7)):
        pts = [s for s in signals if s["action"] == action and s["date"] in lookup]
        if pts:
            fig.add_trace(go.Scatter(
                x=[p["date"] for p in pts], y=[lookup[p["date"]] for p in pts], name=action, mode="markers",
                marker=dict(symbol=symbol, size=11, color=colour(slot, dark),
                            line=dict(width=1.5, color=DIVERGING_MID[int(dark)])),
                hovertemplate=f"{action} signal %{{x}} (executed next bar)<extra></extra>"))
    return _layout(fig, title, "Price", 440)


# ------------------------------------------------------------------ v4 strategy lab
def strategy_chart(chart: dict, title: str, dark=False, show: list | None = None):
    """Candlestick + overlays + BUY/SELL markers, with one sub-panel per indicator (one y-axis each)."""
    from plotly.subplots import make_subplots

    panels = list(chart.get("subpanels", {}))
    rows = 1 + len(panels)
    heights = [0.62] + [0.38 / max(1, len(panels))] * len(panels) if panels else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=heights,
                        subplot_titles=[title] + panels)
    o = chart["ohlc"]
    fig.add_trace(go.Candlestick(x=o["dates"], open=o.get("open"), high=o.get("high"), low=o.get("low"),
                                 close=o["close"], name="Price", increasing_line_color=colour(2, dark),
                                 decreasing_line_color=colour(7, dark), showlegend=True), row=1, col=1)
    for slot, (name, pts) in enumerate(chart.get("overlays", {}).items()):
        if show is not None and name not in show:
            continue
        fig.add_trace(go.Scatter(x=pts["dates"], y=pts["values"], name=name, mode="lines",
                                 line=dict(width=1.6, color=colour(slot % 6, dark)),
                                 hovertemplate=f"{name}: %{{y:,.2f}}<extra></extra>"), row=1, col=1)
    for action, symbol, slot in (("BUY", "triangle-up", 2), ("SELL", "triangle-down", 7)):
        pts = [m for m in chart.get("markers", []) if m["action"] == action]
        if pts:
            fig.add_trace(go.Scatter(
                x=[m["date"] for m in pts], y=[m["price"] for m in pts], mode="markers", name=action,
                marker=dict(symbol=symbol, size=10, color=colour(slot, dark),
                            line=dict(width=1, color=DIVERGING_MID[int(dark)])),
                customdata=[[m["side"], m["reason"]] for m in pts],
                hovertemplate=f"{action} %{{x}}<br>%{{customdata[0]}} · %{{customdata[1]}}<br>decided at close; "
                              "filled per execution model<extra></extra>"), row=1, col=1)
    for r, name in enumerate(panels, start=2):
        p = chart["subpanels"][name]
        if p.get("bars"):
            fig.add_trace(go.Bar(x=p["bars"]["dates"], y=p["bars"]["values"], name=f"{name} histogram",
                                 marker_color=NEUTRAL[int(dark)], opacity=0.5, showlegend=False), row=r, col=1)
        for slot, (sname, pts) in enumerate(p["series"].items()):
            fig.add_trace(go.Scatter(x=pts["dates"], y=pts["values"], name=sname, mode="lines",
                                     line=dict(width=1.5, color=colour(slot, dark)), showlegend=False),
                          row=r, col=1)
        for lvl in p.get("levels", []):
            fig.add_hline(y=lvl, line=dict(width=1, dash="dot", color=NEUTRAL[int(dark)]), row=r, col=1)
        if p.get("range"):
            fig.update_yaxes(range=p["range"], row=r, col=1)
        if p.get("percent"):
            fig.update_yaxes(tickformat=".0%", row=r, col=1)
    fig.update_layout(height=430 + 170 * len(panels), margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"),
                      xaxis_rangeslider_visible=False)
    fig.update_xaxes(showgrid=False)
    return fig


def monthly_heatmap(monthly: dict, title="Monthly returns", dark=False):
    blue, red, mid = colour(0, dark), colour(7, dark), DIVERGING_MID[int(dark)]
    vals = np.array(monthly["values"], dtype=float)
    lim = float(np.nanmax(np.abs(vals))) if vals.size and np.isfinite(vals).any() else 0.1
    text = [[("" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1%}") for v in row]
            for row in monthly["values"]]
    fig = go.Figure(go.Heatmap(z=vals, x=monthly["columns"], y=[str(y) for y in monthly["years"]], zmin=-lim, zmax=lim,
                               colorscale=[[0, red], [0.5, mid], [1, blue]], text=text, texttemplate="%{text}",
                               textfont=dict(size=9), xgap=2, ygap=2,
                               hovertemplate="%{y} %{x}: %{z:.2%}<extra></extra>"))
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14)), height=max(260, 28 * len(monthly["years"]) + 90),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def trade_histogram(dist: dict, name: str, dark=False, slot=0):
    edges, counts = dist.get("edges") or [], dist.get("counts") or []
    fig = go.Figure()
    if counts:
        mids = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
        fig.add_trace(go.Bar(x=mids, y=counts, name=name, marker=dict(color=colour(slot, dark), line=dict(width=0)),
                             width=[(b - a) * 0.9 for a, b in zip(edges[:-1], edges[1:])],
                             hovertemplate="%{x:.2%}: %{y} trades<extra></extra>"))
        fig.add_vline(x=0, line=dict(width=1, color=NEUTRAL[int(dark)]))
    fig.update_xaxes(tickformat=".0%", title="Trade return (on capital)")
    fig = _layout(fig, f"{name}: trade returns ({dist.get('n', 0)} trades)", "Trades", 260)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def drawdowns(series: dict, title="Drawdown", dark=False):
    fig = go.Figure()
    for slot, (name, pts) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=pts["dates"], y=pts["values"], name=name, mode="lines",
                                 line=dict(width=1.6, color=colour(slot, dark)), hovertemplate="%{y:.1%}"))
    return _layout(fig, title, None, 280, percent=True)


# ------------------------------------------------------------------ monte carlo lab
def _money(v: float) -> str:
    return f"{v:,.0f}"


def monte_carlo_fan(fan: dict, periods: int, initial_capital: float, dark=False, title=None):
    """Equity fan: representative paths, shaded 5-95 / 25-75 bands, percentile lines and a bold median."""
    x = np.asarray(fan["step"], dtype=float) / periods
    pct = {k: np.asarray(v, dtype=float) for k, v in fan["percentiles"].items()}
    main, grey = colour(0, dark), NEUTRAL[int(dark)]
    fig = go.Figure()
    for i, path in enumerate(fan.get("samples") or []):
        fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(width=0.8, color=_alpha(grey, 0.35)),
                                 name="Sample paths", legendgroup="samples", showlegend=i == 0, hoverinfo="skip"))
    bands = (("p5", "p95", 0.13, "5th-95th percentile"), ("p25", "p75", 0.28, "25th-75th percentile"))
    for lo, hi, a, label in bands:
        fig.add_trace(go.Scatter(x=x, y=pct[hi], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=pct[lo], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_alpha(main, a), name=label, hoverinfo="skip"))
    lines_spec = (("p95", "95th percentile", dict(width=1.2, dash="dot")),
                  ("p75", "75th percentile", dict(width=1.2)),
                  ("p50", "Median", dict(width=3.2)),
                  ("p25", "25th percentile", dict(width=1.2)),
                  ("p5", "5th percentile", dict(width=1.2, dash="dot")))
    for key, label, style in lines_spec:
        fig.add_trace(go.Scatter(x=x, y=pct[key], mode="lines", name=label, line=dict(color=main, **style),
                                 showlegend=key == "p50", hovertemplate=f"{label}: %{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[initial_capital] * 2, mode="lines", hoverinfo="skip",
                             name=f"Starting capital {_money(initial_capital)}",
                             line=dict(width=1.4, dash="dash", color=grey)))
    for key, label in (("p95", "P95"), ("p50", "Median"), ("p5", "P5")):
        fig.add_annotation(x=x[-1], y=pct[key][-1], text=f"{label} {_money(pct[key][-1])}", showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=12, color=main))
    fig = _layout(fig, title, "Portfolio value", 540)
    fig.update_xaxes(title="Years from start", hoverformat=".2f", ticksuffix="y", range=[0, x[-1]])
    fig.update_yaxes(tickformat=",.0f")
    fig.update_layout(margin=dict(r=120, t=110))  # room for a legend that wraps onto three rows on phones
    return fig


def _histogram_bars(values, bins=50):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    m = float(np.median(v))
    if np.ptp(v) <= 1e-9 * max(1.0, abs(m)):  # e.g. full-length shuffle: every path ends at the same wealth
        half = max(abs(m) * 0.01, 1e-4)
        counts, edges = np.histogram(v, bins=1, range=(m - half, m + half))
    else:
        counts, edges = np.histogram(v, bins=bins)
    return counts, edges


def distribution_histogram(values, title: str, x_title: str, dark=False, percent=False, reference=None,
                           reference_label=None, slot=0, height=340):
    """Histogram with median and 5th/95th percentile markers; bins beyond ``reference`` in a second colour."""
    v = np.asarray(values, dtype=float)
    counts, edges = _histogram_bars(v)
    mids, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    base, alt = colour(slot, dark), colour(1, dark)
    colours = [alt if reference is not None and m < reference else base for m in mids]
    share = counts / max(counts.sum(), 1)
    xfmt = ".1%" if percent else ",.0f"
    fig = go.Figure(go.Bar(x=mids, y=counts, width=widths * 0.92, marker=dict(color=colours, line=dict(width=0)),
                           customdata=np.c_[edges[:-1], edges[1:], share], name=title,
                           hovertemplate=(f"%{{customdata[0]:{xfmt}}} to %{{customdata[1]:{xfmt}}}<br>"
                                          "%{y} paths (%{customdata[2]:.1%})<extra></extra>")))
    grey = NEUTRAL[int(dark)]
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    fmt = (lambda a: f"{a:.1%}") if percent else _money
    markers = [(p50, f"Median {fmt(p50)}", "solid", 2), (p5, f"P5 {fmt(p5)}", "dot", 1.4),
               (p95, f"P95 {fmt(p95)}", "dot", 1.4)]
    for i, (xv, label, dash, w) in enumerate(markers):
        fig.add_vline(x=xv, line=dict(width=w, dash=dash, color=grey))
        # median label one row above the tail labels so they do not overlap on narrow distributions
        fig.add_annotation(x=xv, y=1, yref="paper", yanchor="bottom", text=label, showarrow=False,
                           font=dict(size=11), yshift=18 if i == 0 else 2)
    if reference is not None:
        fig.add_vline(x=reference, line=dict(width=1.4, dash="dash", color=alt))
        if reference_label:
            fig.add_annotation(x=reference, y=0.97, yref="paper", text=reference_label, showarrow=False,
                               xanchor="right", yanchor="top", xshift=-4, font=dict(size=11, color=alt))
    fig = _layout(fig, title, "Paths", height)
    fig.update_xaxes(title=x_title, tickformat=".0%" if percent else ",.0f")
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(t=96))
    return fig


# ------------------------------------------------------------------ fundamental analysis
def fundamentals_bars(labels: list, series: dict, y_title: str, title=None, dark=False, height=340):
    """Grouped bars per reporting period; a missing value (None) is a gap, never a zero bar."""
    fig = go.Figure()
    for slot, (name, values) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=labels, y=list(values), name=name,
                             marker=dict(color=colour(slot, dark), line=dict(width=0)),
                             hovertemplate="%{x}: %{y:,.2f}<extra>%{fullData.name}</extra>"))
    fig = _layout(fig, title, y_title, height)
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_xaxes(type="category")
    fig.update_yaxes(exponentformat="B")  # 600B rather than the SI "600G"
    return fig


def fundamentals_lines(labels: list, series: dict, y_title: str, title=None, dark=False, percent_fraction=False,
                       suffix="", height=320):
    """Lines per reporting period. ``percent_fraction`` formats fractions as % (0.25 -> 25%); otherwise values
    are shown as given with ``suffix`` (e.g. percentages reported as 71.5 -> '71.5%')."""
    fig = go.Figure()
    for slot, (name, values) in enumerate(series.items()):
        hover = "%{x}: %{y:.1%}" if percent_fraction else "%{x}: %{y:.2f}" + suffix
        fig.add_trace(go.Scatter(x=labels, y=values, name=name, mode="lines+markers", connectgaps=False,
                                 line=dict(width=2, color=colour(slot, dark)), marker=dict(size=6),
                                 hovertemplate=hover + "<extra>%{fullData.name}</extra>"))
    fig = _layout(fig, title, y_title, height, percent=percent_fraction)
    fig.update_xaxes(type="category")
    if suffix and not percent_fraction:
        fig.update_yaxes(ticksuffix=suffix)
    return fig


# ------------------------------------------------------------------ fixed-endpoint shuffle analysis
def fixed_endpoint_paths(fan: dict, periods: int, initial_capital: float, dark=False, title=None):
    """Reordered histories with a common start and end. Paths are ranked by max drawdown (deepest first)."""
    x = np.asarray(fan["step"], dtype=float) / periods
    samples = fan.get("samples") or []
    mdds = fan.get("sample_max_drawdown") or []
    main, grey, worst = colour(0, dark), NEUTRAL[int(dark)], colour(7, dark)
    p5, p95 = np.asarray(fan["percentiles"]["p5"], float), np.asarray(fan["percentiles"]["p95"], float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=p95, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=p5, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=_alpha(main, 0.12), name="5th-95th percentile", hoverinfo="skip"))
    for i, path in enumerate(samples):
        fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(width=0.8, color=_alpha(grey, 0.35)),
                                 name="Sample orderings", legendgroup="s", showlegend=i == 1, hoverinfo="skip"))
    if samples:
        for idx, label, col in ((0, "Deepest drawdown", worst), (len(samples) - 1, "Shallowest drawdown", main)):
            dd = f" ({mdds[idx]:.1%})" if idx < len(mdds) else ""
            fig.add_trace(go.Scatter(x=x, y=samples[idx], mode="lines", line=dict(width=2.2, color=col),
                                     name=label + dd, hovertemplate="%{y:,.0f}<extra>" + label + "</extra>"))
    end = samples[0][-1] if samples else initial_capital
    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[initial_capital, end], mode="markers",
                             marker=dict(size=9, color=grey, symbol="circle"), name="Common start and end",
                             hovertemplate="%{y:,.0f}<extra>common to every path</extra>"))
    fig.add_hline(y=initial_capital, line=dict(width=1, dash="dash", color=grey))
    fig = _layout(fig, title, "Portfolio value", 500)
    fig.update_xaxes(title="Years from start", ticksuffix="y", hoverformat=".2f", range=[0, x[-1]])
    fig.update_yaxes(tickformat=",.0f")
    fig.update_layout(hovermode="closest", margin=dict(t=110))
    return fig


def event_probabilities(events: list[dict], dark=False, title="Probability of path events"):
    """Horizontal bars of estimated probabilities with 95% interval error bars."""
    labels = [e["label"] for e in events]
    p = [e["probability"] for e in events]
    lo = [e["probability"] - e["ci_low"] for e in events]
    hi = [e["ci_high"] - e["probability"] for e in events]
    fig = go.Figure(go.Bar(x=p, y=labels, orientation="h", marker=dict(color=colour(0, dark), line=dict(width=0)),
                           error_x=dict(type="data", symmetric=False, array=hi, arrayminus=lo,
                                        color=NEUTRAL[int(dark)], thickness=1.2),
                           customdata=[[e["ci_low"], e["ci_high"], e["count"], e["n"]] for e in events],
                           hovertemplate="%{y}: %{x:.1%} (95% CI %{customdata[0]:.1%}-%{customdata[1]:.1%}; "
                                         "%{customdata[2]} of %{customdata[3]} orderings)<extra></extra>"))
    fig = _layout(fig, title, None, 80 + 42 * len(events))
    fig.update_xaxes(tickformat=".0%", range=[0, 1.05], title="Estimated probability")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig
