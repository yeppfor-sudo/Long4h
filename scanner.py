import os, io, json, time, threading
import requests
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
from concurrent.futures import ThreadPoolExecutor, as_completed

# ===== SETTINGS =====
MIN_PUMP = float(os.getenv("MIN_PUMP", "25"))  # open -> close %
LOOKBACK_HOURS = 24
REPEAT_HOURS = 24
CHART_CANDLES = 100
TF = 4 * 3600
STATE_FILE = "sent.json"
BASES = ["https://api.mexc.com", "https://contract.mexc.com"]

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

session = requests.Session()
lock = threading.Lock()
last_call = [0.0]

def get_json(path, params=None, retries=5):
    for i in range(retries):
        with lock:  # rate limit
            wait = 0.12 - (time.time() - last_call[0])
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.time()
        try:
            j = session.get(BASES[i % 2] + path, params=params, timeout=15).json()
            if j.get("success"):
                return j["data"]
        except Exception:
            pass
        time.sleep(1 + i)
    return None

def get_symbols():
    data = get_json("/api/v1/contract/detail")
    if not data:
        raise SystemExit("Could not load MEXC pairs")
    skip = ("stock", "commodit", "forex", "index", "indices", "metal")
    out = []
    for c in data:
        s = c.get("symbol", "")
        tags = " ".join(c.get("conceptPlate") or []).lower()
        if c.get("state") != 0 or not s.endswith(("_USDT", "_USDC")):
            continue
        if "STOCK" in s or any(k in tags for k in skip):
            continue
        out.append(s)
    return out

def get_klines(symbol):
    """Includes the current (live) candle."""
    end = int(time.time())
    d = get_json(f"/api/v1/contract/kline/{symbol}",
                 {"interval": "Hour4", "start": end - 200 * TF, "end": end})
    if d is None:
        return None
    if not d.get("time"):
        return pd.DataFrame()
    df = pd.DataFrame({
        "time": d["time"], "Open": d["open"], "High": d["high"],
        "Low": d["low"], "Close": d["close"], "Volume": d["vol"]
    }).astype(float)
    df.index = (pd.to_datetime(df["time"], unit="s", utc=True)
                  .dt.tz_convert("Asia/Karachi").dt.tz_localize(None))
    return df

def scan(symbol):
    df = get_klines(symbol)
    if df is None:
        return symbol, None
    if df.empty:
        return symbol, []
    now = time.time()
    close_time = df["time"] + TF
    pump = (df["Close"] / df["Open"] - 1) * 100
    mask = (close_time <= now) & (close_time > now - LOOKBACK_HOURS * 3600) & (pump > MIN_PUMP)
    return symbol, [(t, pump[t]) for t in df.index[mask]]

def make_chart(symbol, df, candle_time, pump):
    emas = {n: df["Close"].ewm(span=n, adjust=False).mean() for n in (6, 12, 20)}
    d = df.tail(CHART_CANDLES)
    colors = mpf.make_marketcolors(up="#2ebd85", down="#f6465d",
                                   edge="inherit", wick="inherit", volume="inherit")
    style = mpf.make_mpf_style(marketcolors=colors, facecolor="white",
                               gridcolor="#f0f0f0", y_on_right=True)
    plots = [mpf.make_addplot(emas[n].tail(CHART_CANDLES), color=c, width=1)
             for n, c in zip((6, 12, 20), ("#f0b90b", "#e040fb", "#7e57c2"))]
    if candle_time in d.index:
        arrow = pd.Series(float("nan"), index=d.index)
        arrow[candle_time] = d.loc[candle_time, "Low"] * 0.96
        plots.append(mpf.make_addplot(arrow, type="scatter", marker="^",
                                      markersize=120, color="#2962ff"))
    fig, _ = mpf.plot(d, type="candle", style=style, volume=True, addplot=plots,
                      figsize=(12, 7), returnfig=True,
                      title=f"{symbol}  4H  |  +{pump:.2f}%  |  EMA 6/12/20")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

def send_photo(image, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    for _ in range(5):
        try:
            r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption},
                              files={"photo": ("chart.png", image, "image/png")},
                              timeout=60)
            j = r.json()
            if j.get("ok"):
                return True
            print("Telegram error:", j.get("description"))
            time.sleep(j.get("parameters", {}).get("retry_after", 3))
        except Exception as e:
            print("Telegram request failed:", type(e).__name__)
            time.sleep(3)
    return False

def load_state():
    try:
        with open(STATE_FILE) as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    cutoff = time.time() - REPEAT_HOURS * 3600
    return {s: t for s, t in data.items() if t > cutoff}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def main():
    state = load_state()
    save_state(state)
    symbols = get_symbols()
    print(f"Scanning {len(symbols)} pairs...")

    results, failed = [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(scan, s) for s in symbols]):
            symbol, hits = f.result()
            if hits is None:
                failed += 1
            elif hits:
                t, p = max(hits, key=lambda x: x[1])
                results.append((symbol, t, p))

    results.sort(key=lambda x: x[2], reverse=True)
    print(f"Found: {len(results)} | Failed: {failed}")

    send_errors = 0
    for symbol, t, pump in results:
        if symbol in state:
            print(f"{symbol}: already sent in last {REPEAT_HOURS}h")
            continue
        df = get_klines(symbol)  # fresh data for real-time chart
        if df is None or df.empty:
            send_errors += 1
            continue
        price = df["Close"].iloc[-1]
        since = (price / df.loc[t, "Close"] - 1) * 100 if t in df.index else 0
        link = f"https://futures.mexc.com/exchange/{symbol}"
        caption = (f"🚀 {symbol} (4H)\n"
                   f"Candle pump: +{pump:.2f}%\n"
                   f"Candle open: {t:%d-%b %H:%M} PKT\n"
                   f"Live price: {price:g}\n"
                   f"Since candle close: {since:+.2f}%\n{link}")
        if send_photo(make_chart(symbol, df, t, pump), caption):
            state[symbol] = time.time()
            save_state(state)
            time.sleep(1.5)
        else:
            send_errors += 1

    if send_errors or (symbols and failed > len(symbols) * 0.2):
        raise SystemExit(f"Problems: send errors={send_errors}, load failures={failed}")

if __name__ == "__main__":
    main()
