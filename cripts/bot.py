import json
import os
import urllib.request
from datetime import datetime, timezone

BINANCE_BASE = "https://data-api.binance.vision/api/v3"
DATA_PATH = "data/portfolio.json"

POSITION_SIZE = 500.0
MAX_OPEN_POSITIONS = 10
TAKE_PROFIT_PCT = 2.0
STOP_LOSS_PCT = -3.0
MIN_CONFIDENCE_TO_BUY = 62  # Out of 100
LEARNING_RATE = 0.08
WEIGHT_MIN, WEIGHT_MAX = 0.4, 2.2

STABLE_BASES = {
    "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "GBP",
    "AEUR", "USTC", "USDE", "WBTC", "STETH", "PAXG"
}


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "PaperTraderBot/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_portfolio():
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "starting_balance": 5000.0,
        "cash": 5000.0,
        "total_equity": 5000.0,
        "daily_start_equity": 5000.0,
        "daily_date": "",
        "last_updated": None,
        "open_positions": [],
        "closed_trades": [],
        "equity_history": [],
        "signal_weights": {
            "breakout_strength": 1.0,
            "volume_surge": 1.0,
            "trend_alignment": 1.0,
            "momentum_push": 1.0,
        },
        "signal_stats": {"wins": 0, "losses": 0},
    }


def save_portfolio(data):
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_top_100_usdt_pairs():
    tickers = fetch_json(f"{BINANCE_BASE}/ticker/24hr")
    filtered = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT"):
            continue
        base = sym[:-4]
        if base in STABLE_BASES or base.endswith(("UP", "DOWN", "BEAR", "BULL")):
            continue
        quote_vol = float(t.get("quoteVolume", 0))
        last_price = float(t.get("lastPrice", 0))
        if quote_vol > 0 and last_price > 0:
            filtered.append({
                "symbol": sym,
                "base": base,
                "price": last_price,
                "quoteVolume": quote_vol,
                "priceChangePercent": float(t.get("priceChangePercent", 0)),
            })
    filtered.sort(key=lambda x: x["quoteVolume"], reverse=True)
    return filtered[:100]


def clamp(val, low, high):
    return max(low, min(high, val))


def evaluate_breakout(symbol, weights):
    """Fetch last 25 15m candles and return (score_0_100, features, reason, price) or None."""
    try:
        klines = fetch_json(f"{BINANCE_BASE}/klines?symbol={symbol}&interval=15m&limit=25")
    except Exception:
        return None
    if len(klines) < 22:
        return None

    prev_candles = klines[:-2]
    last_candle = klines[-2]

    closes_prev = [float(c[4]) for c in prev_candles]
    highs_prev = [float(c[2]) for c in prev_candles[-20:]]
    vols_prev = [float(c[7]) for c in prev_candles[-20:]]

    recent_high = max(highs_prev)
    avg_vol = sum(vols_prev) / len(vols_prev) if vols_prev else 1.0
    sma_20 = sum(closes_prev[-20:]) / 20.0

    last_open = float(last_candle[1])
    last_close = float(last_candle[4])
    last_vol = float(last_candle[7])

    if recent_high <= 0 or avg_vol <= 0 or last_open <= 0:
        return None

    breakout_pct = ((last_close - recent_high) / recent_high) * 100.0
    vol_ratio = last_vol / avg_vol
    trend_pct = ((last_close - sma_20) / sma_20) * 100.0
    candle_gain_pct = ((last_close - last_open) / last_open) * 100.0

    if breakout_pct <= 0.05 or vol_ratio < 1.3:
        return None

    f_breakout = clamp(breakout_pct / 2.0, 0.0, 1.0)
    f_volume = clamp((vol_ratio - 1.0) / 2.5, 0.0, 1.0)
    f_trend = clamp(trend_pct / 3.0, 0.0, 1.0)
    f_momentum = clamp(candle_gain_pct / 2.0, 0.0, 1.0)

    features = {
        "breakout_strength": round(f_breakout, 3),
        "volume_surge": round(f_volume, 3),
        "trend_alignment": round(f_trend, 3),
        "momentum_push": round(f_momentum, 3),
    }

    weighted_sum = sum(features[k] * weights.get(k, 1.0) for k in features)
    max_possible = sum(weights.get(k, 1.0) for k in features)
    score = int(round((weighted_sum / max_possible) * 100)) if max_possible > 0 else 0
    score = clamp(score, 1, 99)

    reason = (
        f"Broke {breakout_pct:.2f}% above 5h high (${recent_high:.6g}) with "
        f"{vol_ratio:.2f}x average volume, {trend_pct:+.2f}% vs 20-candle average, "
        f"and a {candle_gain_pct:+.2f}% breakout candle."
    )
    return score, features, reason, last_close


def adapt_weights(portfolio, trade, is_win):
    """Gradually reinforce signals that were strong on winning trades and soften on losses."""
    direction = 1.0 if is_win else -1.0
    features = trade.get("signal_features", {})
    weights = portfolio["signal_weights"]

    for key, strength in features.items():
        if key in weights:
            delta = LEARNING_RATE * direction * strength
            weights[key] = round(clamp(weights[key] + delta, WEIGHT_MIN, WEIGHT_MAX), 3)

    if is_win:
        portfolio["signal_stats"]["wins"] += 1
    else:
        portfolio["signal_stats"]["losses"] += 1


def main():
    now = datetime.now(timezone.utc)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = now.strftime("%Y-%m-%d")

    portfolio = load_portfolio()
    top_100 = get_top_100_usdt_pairs()
    price_map = {coin["symbol"]: coin["price"] for coin in top_100}

    for pos in portfolio["open_positions"]:
        sym = pos["symbol"]
        if sym not in price_map:
            try:
                p = fetch_json(f"{BINANCE_BASE}/ticker/price?symbol={sym}")
                price_map[sym] = float(p["price"])
            except Exception:
                price_map[sym] = pos["current_price"]

    still_open = []
    for pos in portfolio["open_positions"]:
        sym = pos["symbol"]
        cur_price = price_map.get(sym, pos["current_price"])
        entry_price = pos["entry_price"]
        qty = pos["quantity"]

        pnl_pct = ((cur_price - entry_price) / entry_price) * 100.0
        pnl_usd = (cur_price - entry_price) * qty

        pos["current_price"] = cur_price
        pos["pnl_pct"] = round(pnl_pct, 2)
        pos["pnl_usd"] = round(pnl_usd, 2)

        if pnl_pct >= TAKE_PROFIT_PCT or pnl_pct <= STOP_LOSS_PCT:
            exit_reason = "Take Profit (+2%)" if pnl_pct >= TAKE_PROFIT_PCT else "Stop Loss (-3%)"
            proceeds = cur_price * qty
            portfolio["cash"] = round(portfolio["cash"] + proceeds, 2)

            closed = {
                "symbol": sym,
                "base": pos["base"],
                "quantity": qty,
                "entry_price": entry_price,
                "exit_price": cur_price,
                "pnl_usd": round(pnl_usd, 2),
                "pnl_pct": round(pnl_pct, 2),
                "confidence_score": pos["confidence_score"],
                "reason": pos["reason"],
                "exit_reason": exit_reason,
                "opened_at": pos["opened_at"],
                "closed_at": now_iso,
                "signal_features": pos.get("signal_features", {}),
            }
            portfolio["closed_trades"].insert(0, closed)
            portfolio["closed_trades"] = portfolio["closed_trades"][:200]
            adapt_weights(portfolio, closed, is_win=(pnl_pct > 0))
        else:
            still_open.append(pos)

    portfolio["open_positions"] = still_open

    held_symbols = {p["symbol"] for p in portfolio["open_positions"]}
    candidates = []

    if len(portfolio["open_positions"]) < MAX_OPEN_POSITIONS and portfolio["cash"] >= POSITION_SIZE:
        for coin in top_100:
            sym = coin["symbol"]
            if sym in held_symbols:
                continue
            res = evaluate_breakout(sym, portfolio["signal_weights"])
            if res is None:
                continue
            score, features, reason, _ = res
            if score >= MIN_CONFIDENCE_TO_BUY:
                candidates.append({
                    "symbol": sym,
                    "base": coin["base"],
                    "price": coin["price"],
                    "score": score,
                    "features": features,
                    "reason": reason,
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        for cand in candidates:
            if len(portfolio["open_positions"]) >= MAX_OPEN_POSITIONS:
                break
            if portfolio["cash"] < POSITION_SIZE:
                break
            qty = POSITION_SIZE / cand["price"]
            portfolio["cash"] = round(portfolio["cash"] - POSITION_SIZE, 2)
            portfolio["open_positions"].append({
                "symbol": cand["symbol"],
                "base": cand["base"],
                "quantity": round(qty, 8),
                "entry_price": cand["price"],
                "current_price": cand["price"],
                "invested": POSITION_SIZE,
                "pnl_usd": 0.0,
                "pnl_pct": 0.0,
                "confidence_score": cand["score"],
                "reason": cand["reason"],
                "signal_features": cand["features"],
                "opened_at": now_iso,
            })

    open_value = sum(p["current_price"] * p["quantity"] for p in portfolio["open_positions"])
    total_equity = round(portfolio["cash"] + open_value, 2)
    portfolio["total_equity"] = total_equity

    if portfolio.get("daily_date") != today_str:
        portfolio["daily_date"] = today_str
        portfolio["daily_start_equity"] = total_equity

    portfolio["last_updated"] = now_iso
    portfolio["equity_history"].append({"timestamp": now_iso, "equity": total_equity})
    portfolio["equity_history"] = portfolio["equity_history"][-500:]

    save_portfolio(portfolio)
    print(f"[{now_iso}] Equity: ${total_equity:.2f} | Cash: ${portfolio['cash']:.2f} | Open: {len(portfolio['open_positions'])}")


if __name__ == "__main__":
    main()
