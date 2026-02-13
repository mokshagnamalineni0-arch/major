import json
import random
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request, send_file

BASE_DIR = Path(__file__).parent
app = Flask(__name__)
OFFLINE_MODE = True


def _predict_for_symbol(symbol: str, days: int, fallback_start_price: float | None = None) -> list[float]:
    end = datetime.utcnow()
    start = end - timedelta(days=365)

    if not OFFLINE_MODE:
        try:
            df = yf.download(symbol, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d")).dropna()
            if not df.empty:
                close = df["Close"].values
                diffs = np.diff(close)
                avg_change = float(np.mean(diffs)) if len(diffs) else 0.0
                last = float(close[-1])
                return [float(max(0.0, last + (i + 1) * avg_change)) for i in range(days)]
        except Exception:
            pass

    base_prices = {
        "BTC-USD": 60000.0, "ETH-USD": 2500.0, "SOL-USD": 150.0,
        "ADA-USD": 0.45, "XRP-USD": 0.55, "DOGE-USD": 0.12
    }

    start_price = fallback_start_price or base_prices.get(symbol, 100.0)
    random.seed(hash(symbol) & 0xFFFF)
    price = float(start_price)
    preds: list[float] = []
    for _ in range(days):
        price *= (1.0 + random.uniform(-0.02, 0.02))
        preds.append(round(max(0.0, price), 2))
    return preds


@app.route("/")
def index():
    return send_file(str(BASE_DIR / "view.html"))


@app.get("/api/cryptos")
def list_cryptos():
    symbols = {
        "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana",
        "ADA-USD": "Cardano", "XRP-USD": "XRP", "DOGE-USD": "Dogecoin",
    }
    data = []
    for sym, name in symbols.items():
        price = None
        if not OFFLINE_MODE:
            try:
                info = yf.Ticker(sym).history(period="1d")
                if info is not None and not info.empty:
                    price = float(info["Close"].iloc[-1])
            except Exception:
                price = None

        defaults = {
            "BTC-USD": 60000.0, "ETH-USD": 2500.0, "SOL-USD": 150.0,
            "ADA-USD": 0.45, "XRP-USD": 0.55, "DOGE-USD": 0.12,
        }
        if price is None:
            price = defaults.get(sym, 100.0)

        if OFFLINE_MODE:
            random.seed(hash(sym) & 0xFFFF)
            velocity_7d = random.uniform(-5, 5)
            volume_trend_7d = random.uniform(0.8, 1.2)
            change_24h = random.uniform(-3, 3)
            sharpe_30d = random.uniform(-1, 2)
        else:
            velocity_7d, volume_trend_7d, change_24h, sharpe_30d = 0.0, 1.0, 0.0, 0.0
            try:
                hist = yf.download(sym, period="2mo").dropna()
                if not hist.empty and len(hist) > 8:
                    last_close = float(hist["Close"].iloc[-1])
                    prior_close = float(hist["Close"].iloc[-8])
                    if prior_close > 0:
                        velocity_7d = (last_close - prior_close) / prior_close * 100.0

                    vol7 = float(hist["Volume"].tail(7).mean())
                    vol30 = float(hist["Volume"].tail(min(30, len(hist))).mean())
                    if vol30 > 0:
                        volume_trend_7d = vol7 / vol30

                    if len(hist) >= 2 and float(hist["Close"].iloc[-2]) > 0:
                        change_24h = (last_close - float(hist["Close"].iloc[-2])) / float(hist["Close"].iloc[-2]) * 100.0

                    rets = hist["Close"].pct_change().dropna().tail(30)
                    if len(rets) > 2:
                        mu, sigma = float(rets.mean()), float(rets.std())
                        if sigma > 0:
                            sharpe_30d = (mu / sigma) * (365 ** 0.5)
            except Exception:
                velocity_7d, volume_trend_7d, change_24h, sharpe_30d = 0.0, 1.0, 0.0, 0.0

        data.append({
            "symbol": sym,
            "name": name,
            "price": float(price),
            "velocity_7d": float(velocity_7d),
            "volume_trend_7d": float(volume_trend_7d),
            "change_24h": float(change_24h),
            "sharpe_30d": float(sharpe_30d),
        })
    return jsonify(data)


@app.get("/api/historical")
def historical():
    symbol = request.args.get("symbol")
    days = int(request.args.get("days", 90))
    end = datetime.utcnow()
    start = end - timedelta(days=days * 2)

    if not OFFLINE_MODE:
        try:
            df = yf.download(symbol, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d")).dropna().tail(days)
            if df is not None and not df.empty:
                return jsonify({
                    "dates": [d.strftime("%Y-%m-%d") for d in df.index.to_pydatetime()],
                    "close": df["Close"].round(2).tolist(),
                })
        except Exception:
            pass

    base_prices = {
        "BTC-USD": 60000.0, "ETH-USD": 2500.0, "SOL-USD": 150.0,
        "ADA-USD": 0.45, "XRP-USD": 0.55, "DOGE-USD": 0.12
    }
    dates = [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days, 0, -1)]
    price = base_prices.get(symbol, 100.0)
    series = []
    random.seed(42)
    for _ in range(days):
        price *= (1.0 + random.uniform(-0.02, 0.02))
        series.append(round(max(0.0, price), 2))
    return jsonify({"dates": dates, "close": series})


@app.get("/api/predictions")
def predictions():
    symbol = request.args.get("symbol")
    days = int(request.args.get("days", 30))
    preds = _predict_for_symbol(symbol, days)
    return jsonify({"predictions": preds})


@app.post("/api/portfolio")
def portfolio():
    body = request.get_json(force=True) or {}
    investment = float(body.get("investment", 1000))
    cryptos = body.get("cryptos", [])
    period = int(body.get("period", 30))
    strategy = (body.get("strategy") or "equal").lower()
    invest_mode = (body.get("invest_mode") or "lump_sum").lower()

    if not cryptos:
        return jsonify({
            "portfolio": [],
            "total_investment": 0,
            "total_predicted_value": 0,
            "total_return": 0,
            "return_percentage": 0
        })

    allocation_pct = 100.0 / len(cryptos)
    rows, total_predicted_value = [], 0.0
    metrics_cache = {}

    try:
        cryptos_info = {c["symbol"]: c for c in list_cryptos().get_json()}
        metrics_cache = cryptos_info
    except Exception:
        metrics_cache = {}

    raw_items = []
    for sym in cryptos:
        sym = sym.upper()
        m_cached = metrics_cache.get(sym)
        current_price = float(m_cached.get("price", 0.0)) if m_cached else 0.0

        if current_price <= 0 and not OFFLINE_MODE:
            try:
                hist = yf.Ticker(sym).history(period="5d")
                current_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
            except Exception:
                current_price = 0.0

        pred_list = _predict_for_symbol(sym, max(1, period),
                                        fallback_start_price=current_price if current_price > 0 else None)
        pred_price = float(pred_list[-1]) if pred_list else current_price

        weight = 1.0
        m = metrics_cache.get(sym)
        if m:
            if strategy.startswith("velocity"):
                weight = max(0.0, 1.0 + float(m.get("velocity_7d", 0.0)) / 50.0)
            elif strategy.startswith("volume"):
                weight = max(0.1, float(m.get("volume_trend_7d", 1.0)))

        risk = (body.get("risk") or "moderate").lower()
        risk_mult = 1.0 if risk == "moderate" else (0.8 if risk == "conservative" else 1.2)
        weight *= risk_mult

        raw_items.append({
            "symbol": sym,
            "current_price": current_price,
            "pred_price": pred_price,
            "weight": max(0.0, float(weight)),
            "metrics": m or {}
        })

    total_weight = sum(item["weight"] for item in raw_items) or 1.0

    for item in raw_items:
        sym = item["symbol"]
        current_price = item["current_price"]
        pred_price = item["pred_price"]
        norm_weight = item["weight"] / total_weight

        if current_price <= 0:
            defaults = {
                "BTC-USD": 60000.0, "ETH-USD": 2500.0, "SOL-USD": 150.0,
                "ADA-USD": 0.45, "XRP-USD": 0.55, "DOGE-USD": 0.12
            }
            current_price = float(defaults.get(sym, 100.0))

        m = item["metrics"]
        if (not pred_price) or pred_price <= 0:
            vel = float(m.get("velocity_7d", 0.0)) if m else 0.0
            growth = (1.0 + vel / 100.0) ** max(1.0, period / 7.0)
            pred_price = max(0.0, current_price * growth)

        capital = investment * norm_weight
        shares = capital / current_price if current_price > 0 else 0.0

        if invest_mode == "dca":
            dca_price = (current_price + pred_price) / 2.0
            shares = capital / dca_price if dca_price > 0 else 0.0

        predicted_value = shares * pred_price
        expected_return_pct = ((pred_price - current_price) / current_price * 100.0) if current_price > 0 else 0.0
        signal = "buy" if expected_return_pct > 2 else ("sell" if expected_return_pct < -2 else "hold")

        total_predicted_value += predicted_value

        rows.append({
            "symbol": sym,
            "allocation": round(norm_weight * 100.0, 2),
            "current_price": current_price,
            "predicted_price": pred_price,
            "shares": shares,
            "return": expected_return_pct,
            "signal": signal,
            "velocity_7d": float(m.get("velocity_7d", 0.0)) if m else 0.0,
            "volume_trend_7d": float(m.get("volume_trend_7d", 1.0)) if m else 1.0,
            "change_24h": float(m.get("change_24h", 0.0)) if m else 0.0,
            "sharpe_30d": float(m.get("sharpe_30d", 0.0)) if m else 0.0,
        })

    total_return_value = total_predicted_value - investment
    return_percentage = (total_return_value / investment * 100.0) if investment > 0 else 0.0

    return jsonify({
        "portfolio": rows,
        "total_investment": investment,
        "total_predicted_value": total_predicted_value,
        "total_return": total_return_value,
        "return_percentage": return_percentage,
        "strategy": strategy,
        "invest_mode": invest_mode,
    })


@app.get("/api/correlation")
def correlation():
    symbols = [s.strip().upper() for s in request.args.get("symbols", "").split(",") if s.strip()]
    if not symbols:
        return jsonify({"symbols": [], "matrix": []})

    frames = []
    for s in symbols:
        try:
            df = yf.download(s, period="6mo").dropna()
            if not df.empty:
                frames.append(df["Close"].pct_change().dropna().rename(s))
        except Exception:
            continue

    if not frames:
        return jsonify({"symbols": symbols, "matrix": [[1.0 for _ in symbols] for _ in symbols]})

    data = pd.concat(frames, axis=1).dropna()
    corr = data.corr().reindex(index=symbols, columns=symbols).fillna(0.0)
    return jsonify({"symbols": symbols, "matrix": corr.values.tolist()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False, use_reloader=False)
