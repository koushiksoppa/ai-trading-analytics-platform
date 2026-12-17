"""Rule-based trend classification for a single instrument."""


def analyze_trend(data):
    """Classify the latest bar as BULLISH / BEARISH / NEUTRAL.

    Expects a frame produced by ``indicators.add_all_indicators``.
    """
    latest = data.iloc[-1]
    close, sma20, ema20 = latest["Close"], latest["SMA"], latest["EMA"]
    rsi_value, macd_line, signal = latest["RSI"], latest["MACD"], latest["Signal"]

    trend, recommendation = "NEUTRAL", "HOLD"

    if close > sma20 and close > ema20 and macd_line > signal and rsi_value < 70:
        trend, recommendation = "BULLISH", "BUY"
    elif close < sma20 and close < ema20 and macd_line < signal and rsi_value > 30:
        trend, recommendation = "BEARISH", "SELL"

    long_term = None
    if "SMA_200" in data and data["SMA_200"].notna().iloc[-1]:
        long_term = "ABOVE 200D" if close > latest["SMA_200"] else "BELOW 200D"

    return {
        "Trend": trend,
        "Recommendation": recommendation,
        "Long-term Regime": long_term,
        "RSI": round(float(rsi_value), 2),
        "Close": round(float(close), 2),
    }
