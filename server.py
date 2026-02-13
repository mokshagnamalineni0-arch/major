    import json
    from datetime import datetime, timedelta
    from pathlib import Path
    from typing import List, Dict, Any
    import numpy as np
    import pandas as pd
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import yfinance as yf
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from Xgboost_model import XGBoost_Predictor

BASE_DIR = Path(__file__).parent
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = BASE_DIR / "view.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))

@app.get("/api/cryptos")
def list_cryptos():
    symbols = {
        "btc-usd": "Bitcoin",
        "eth-usd": "Ethereum",
        "sol-usd": "Solana",
        "ada-usd": "Cardano",
        "xrp-usd": "XRP",
        "doge-usd": "Dogecoin",
    }
    data = []
    for sym, name in symbols.items():
        try:
            info = yf.Ticker(sym).history(period="1d")
            price = float(info["Close"].iloc[-1]) if not info.empty else np.nan
        except Exception:
            price = np.nan
        data.append({"symbol": sym, "name": name, "price": 0.0 if np.isnan(price) else price})
    return JSONResponse(data)

@app.get("/api/historical")
def historical(symbol: str, days: int = 90):
    end = datetime.utcnow()
    start = end - timedelta(days=days * 2)
    df = yf.download(symbol, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d")).dropna()
    df = df.tail(days)
    return JSONResponse({
        "dates": [d.strftime("%Y-%m-%d") for d in df.index.to_pydatetime()],
        "close": df["Close"].round(2).tolist(),
    })

@app.get("/api/predictions")
def predictions(symbol: str, days: int = 30):
    end = datetime.utcnow()
    start = end - timedelta(days=365)
    df = yf.download(symbol, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d")).dropna()
    if df.empty:
        return JSONResponse({"predictions": []})
    close = df["Close"].values
    diffs = np.diff(close)
    avg_change = float(np.mean(diffs)) if len(diffs) else 0.0
    last = float(close[-1])
    preds = [last + (i + 1) * avg_change for i in range(days)]
    return JSONResponse({"predictions": [float(max(0.0, p)) for p in preds]})

@app.get("/api/metrics")
def metrics(symbol: str, backtest_days: int = 60):
    end = datetime.utcnow()
    start = end - timedelta(days=max(365, backtest_days * 3))
    df = yf.download(symbol, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d")).dropna()
    if df.empty or len(df) < backtest_days + 2:
        return JSONResponse({"rmse": None, "mae": None, "mape": None, "r2": None})
    close = df["Close"].values.astype(float)
    eps = 1e-9
    y_true_list, y_pred_list = [], []
    for t in range(len(close) - backtest_days, len(close)):
        hist_close = close[:t]
        if len(hist_close) < 2:
            continue
        avg_change = float(np.mean(np.diff(hist_close))) if len(hist_close) > 1 else 0.0
        y_pred = hist_close[-1] + avg_change
        y_true = close[t]
        y_true_list.append(y_true)
        y_pred_list.append(max(0.0, y_pred))
    if not y_true_list:
        return JSONResponse({"rmse": None, "mae": None, "mape": None, "r2": None})
    y_true_arr = np.array(y_true_list)
    y_pred_arr = np.array(y_pred_list)
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mape = float(np.mean(np.abs((y_true_arr - y_pred_arr) / np.maximum(eps, y_true_arr))) * 100.0)
    r2 = float(r2_score(y_true_arr, y_pred_arr)) if len(np.unique(y_true_arr)) > 1 else None
    return JSONResponse({"rmse": rmse, "mae": mae, "mape": mape, "r2": r2})

@app.post("/api/portfolio")
async def portfolio(request: Request):
    body = await request.json()
    investment = float(body.get("investment", 1000))
    cryptos: List[str] = body.get("cryptos", [])
    period = int(body.get("period", 30))
    if not cryptos:
        return JSONResponse({"portfolio": [], "total_investment": 0, "total_predicted_value": 0, "total_return": 0, "return_percentage": 0})
    allocation_pct = 100.0 / len(cryptos)
    portfolio_rows: List[Dict[str, Any]] = []
    total_predicted_value = 0.0
    for sym in cryptos:
        hist = yf.Ticker(sym).history(period="5d")
        current_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
        pred_resp = predictions(sym, period)
        pred_list = pred_resp.body
        try:
            pred_json = json.loads(pred_list)
            pred_price = float(pred_json["predictions"][-1]) if pred_json["predictions"] else current_price
        except Exception:
            pred_price = current_price
        capital = investment * allocation_pct / 100.0
        shares = capital / current_price if current_price > 0 else 0.0
        predicted_value = shares * pred_price
        expected_return_pct = ((pred_price - current_price) / current_price * 100.0) if current_price > 0 else 0.0
        signal = "buy" if expected_return_pct > 2 else ("sell" if expected_return_pct < -2 else "hold")
        total_predicted_value += predicted_value
        portfolio_rows.append({
            "symbol": sym,
            "allocation": allocation_pct,
            "current_price": current_price,
            "predicted_price": pred_price,
            "shares": shares,
            "return": expected_return_pct,
            "signal": signal,
        })
    total_return_value = total_predicted_value - investment
    return_percentage = (total_return_value / investment * 100.0) if investment > 0 else 0.0
    return JSONResponse({
        "portfolio": portfolio_rows,
        "total_investment": investment,
        "total_predicted_value": total_predicted_value,
        "total_return": total_return_value,
        "return_percentage": return_percentage,
    })

plots_dir = BASE_DIR / "plots"
if plots_dir.exists():
    app.mount("/plots", StaticFiles(directory=str(plots_dir)), name="plots")
