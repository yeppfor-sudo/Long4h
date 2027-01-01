# Manual MEXC pair checker: 30M breakdown, all timeframes, SL/TP, ML check -> Telegram
import os, re, time, requests
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

BASE = "https://contract.mexc.com/api/v1/contract"
BOT = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT = os.environ["TELEGRAM_CHAT_ID"]
SUPPORT_BARS = 10      # 30M support = low of previous 10 candles
RECENT_BARS = 48       # breakdown within last 24 hours
HORIZON = 48           # AI: TP/SL must hit within 24 hours
PAGES = 3              # AI: 3 x 2000 candles of 30M history
TRAIN_PAIRS = 60       # AI: most traded pairs used for training

# name: (MEXC interval, seconds, trend weight)
TFS = {"5M": ("Min5", 300, 2), "15M": ("Min15", 900, 3), "30M": ("Min30", 1800, 5),
       "1H": ("Min60", 3600, 10), "4H": ("Hour4", 14400, 15), "8H": ("Hour8", 28800, 5),
       "1D": ("Day1", 86400, 15), "1W": ("Week1", 604800, 5)}

# ---------- TELEGRAM AND MEXC ----------
def tg(method, data, files=None):
    for _ in range(5):
        wait = 3
        try:
            r = requests.post(f"https://api.telegram.org/bot{BOT}/{method}",
                              data={"chat_id": CHAT, **data},
                              files=files, timeout=90).json()
            if r.get("ok"):
                time.sleep(1.2)
                return
            wait = r.get("parameters", {}).get("retry_after", 3)
            print("Telegram error:", r.get("description"))
        except Exception as e:
            print("Telegram error:", type(e).__name__)
        time.sleep(wait + 1)
    raise RuntimeError("Telegram send failed")

def say(text):
    tg("sendMessage", {"text": text})

def get_json(url, params=None):
    for attempt in range(5):
        time.sleep(0.15)
        try:
            r = requests.get(url, params=params, timeout=20).json()
            if r.get("success"):
                return r["data"]
        except Exception:
            pass
        time.sleep(attempt + 1)
    return None

def kline(symbol, interval, start, end):
    d = get_json(f"{BASE}/kline/{symbol}",
                 {"interval": interval, "start": start, "end": end})
    if not d or not d.get("time"):
        return None
    keys = ["time", "open", "high", "low", "close", "vol"]
    return pd.DataFrame({k: d[k] for k in keys}).astype(float)

def rsi_atr(df):
    c = df["close"]
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    prev = c.shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    return 100 * up / (up + down), tr.ewm(alpha=1 / 14, adjust=False).mean()

# ---------- CHART ANALYSIS ----------
def load(symbol, interval, sec):
    end = int(time.time())
    df = kline(symbol, interval, end - sec * 300, end)
    if df is None:
        return None, None
    df = df.sort_values("time")
    df.index = pd.to_datetime(df["time"], unit="s") + pd.Timedelta(hours=5)  # PKT
    live = df["close"].iloc[-1]
    df = df[df["time"] + sec <= time.time()].copy()   # closed candles only
    if len(df) < 30:
        return None, live
    for n in (6, 12, 20, 50):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    df["rsi"], df["atr"] = rsi_atr(df)
    return df, live

def trend(df):
    x = df.iloc[-1]
    checks = [x["close"] > x["ema20"], x["ema6"] > x["ema20"],
              x["ema20"] > x["ema50"], x["ema20"] > df["ema20"].iloc[-4]]
    score = sum(1 if ok else -1 for ok in checks)
    return "UP" if score >= 2 else "DOWN" if score <= -2 else "SIDEWAYS"

def breakdown(df):
    """Returns (status, candle index, support level)."""
    o, l, c = (df[k].values for k in ["open", "low", "close"])
    e20, n = df["ema20"].values, len(df)
    breaks = []
    for i in range(n - 1, max(SUPPORT_BARS, n - RECENT_BARS) - 1, -1):
        s = l[i - SUPPORT_BARS:i].min()
        if c[i] < o[i] and c[i] < s and c[i] < e20[i]:
            breaks.append((i, s))
    for i, s in breaks:
        if i < n - 1 and np.all(c[i + 1:] < s):
            return "CONFIRMED", i, s
    if breaks and breaks[0][0] == n - 1:
        return "WAITING", n - 1, breaks[0][1]
    if breaks:
        return "FAILED", breaks[0][0], breaks[0][1]
    return "NOT YET", None, l[-SUPPORT_BARS:].min()

def levels(df, status, i, support, live):
    atr = df["atr"].iloc[-1]
    if status == "CONFIRMED":
        entry, high = live, df["high"].iloc[max(0, i - 3):i + 1].max()
    else:
        entry, high = support, df["high"].iloc[-4:].max()
    sl = max(max(high, support) + 0.25 * atr, entry + atr)
    risk = sl - entry
    return entry, sl, [max(entry - k * risk, 0) for k in (1, 2, 3)]

def next_support(df, price):
    if df is None:
        return None
    low = df["low"]
    swings = low[low == low.rolling(5, center=True).min()]
    below = swings[swings < price]
    return below.max() if len(below) else None

def candles(ax, df, title, bars=80):
    d = df.iloc[-bars:]
    x = np.arange(len(d))
    col = np.where(d["close"] >= d["open"], "#00B897", "#F6465D")
    ax.vlines(x, d["low"], d["high"], color=col, linewidth=1)
    body = np.maximum((d["close"] - d["open"]).abs(), d["close"] * 0.0003)
    ax.bar(x, body, bottom=d[["open", "close"]].min(axis=1), color=col, width=0.7)
    for n, color in ((6, "#F0B90B"), (12, "#E84FA0"), (20, "#7B61FF"), (50, "#1E88E5")):
        ax.plot(x, d[f"ema{n}"], color=color, linewidth=1, label=f"EMA{n}")
    step = max(1, len(d) // 4)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(d.index[::step].strftime("%d %b %H:%M"), fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(color="#EEEEEE")
    ax.yaxis.tick_right()

def send_fig(fig, caption):
    img = BytesIO()
    fig.savefig(img, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    tg("sendPhoto", {"caption": caption}, files={"photo": ("chart.png", img.getvalue())})

def analyze(symbol):
    data, live = {}, None
    for name, (interval, sec, _) in TFS.items():
        df, last = load(symbol, interval, sec)
        data[name] = df
        if name == "5M":
            live = last
    m = data["30M"]
    if m is None or live is None:
        say(f"{symbol}: not enough 30M data, try again.")
        return

    status, i, support = breakdown(m)
    score = 40 if status == "CONFIRMED" else 0
    lines = []
    for name, (_, _, weight) in TFS.items():
        df = data[name]
        if df is None:
            lines.append(f"{name}: not enough data")
            continue
        t = trend(df)
        score += weight if t == "DOWN" else weight / 2 if t == "SIDEWAYS" else 0
        x = df.iloc[-1]
        side = "below" if x["close"] < x["ema20"] else "above"
        lines.append(f"{name}: {t} | {side} EMA20 | RSI {x['rsi']:.0f}")

    entry, sl, tps = levels(m, status, i, support, live)
    warn = []
    if status == "CONFIRMED":
        if live >= support:
            verdict = "WAIT - price is back above support"
        elif score >= 70:
            verdict = "STRONG SHORT setup"
        elif score >= 55:
            verdict = "Moderate SHORT setup - use small risk"
        else:
            verdict = "Breakdown confirmed, but other trends are against it"
        if support - live > 2 * m["atr"].iloc[-1]:
            warn.append("Price already far below support - late entry")
    elif status == "WAITING":
        verdict = "WAIT for the next 30M close below support"
    elif status == "FAILED":
        verdict = "NO TRADE - breakdown failed, price reclaimed support"
    else:
        verdict = "NO TRADE - no breakdown yet"
    if m["rsi"].iloc[-1] < 30:
        warn.append("30M RSI oversold - bounce possible")
    if (sl - entry) / entry > 0.08:
        warn.append("SL is more than 8% away - high risk")

    heading = ("SHORT PLAN" if status == "CONFIRMED"
               else "Only if breakdown confirms (recheck first)")
    old = next_support(data["4H"], entry)
    text = (f"{symbol}\nPrice: {live:.8g}\n30M breakdown: {status}\n"
            f"Support: {support:.8g}\nBearish score: {score:.0f}/100\n"
            f"Verdict: {verdict}\n\n" + "\n".join(lines) +
            f"\n\n{heading}\nEntry: {entry:.8g}\nSL: {sl:.8g} ({(sl / entry - 1) * 100:.1f}%)\n" +
            "\n".join(f"TP{k}: {tp:.8g} (1:{k})" for k, tp in enumerate(tps, 1)))
    if old:
        text += f"\nNearest 4H support: {old:.8g}"
    if warn:
        text += "\n\n⚠️ " + "\n⚠️ ".join(warn)
    say(text)

    fig, ax = plt.subplots(figsize=(13, 8))
    candles(ax, m, f"{symbol} | 30M | {status}", bars=100)
    ax.axhline(support, color="black", linestyle="--", label="Support")
    ax.axhline(sl, color="#F6465D", label="SL")
    ax.axhline(entry, color="gray", linestyle=":", label="Entry")
    for k, tp in enumerate(tps, 1):
        ax.axhline(tp, color="#00B897", linestyle="-.", label=f"TP{k}")
    shown = min(len(m), 100)
    if i is not None and i >= len(m) - shown:
        ax.scatter(i - (len(m) - shown), m["high"].iloc[i], marker="v",
                   s=150, color="black", zorder=5)
    ax.legend(fontsize=8, ncol=3)
    send_fig(fig, f"{symbol} 30M: {status}")

    fig, axes = plt.subplots(4, 2, figsize=(16, 18), constrained_layout=True)
    for ax, (name, df) in zip(axes.flat, data.items()):
        if df is None:
            ax.set_title(f"{name}: no data")
            continue
        candles(ax, df, f"{symbol} | {name} | {trend(df)}")
    send_fig(fig, f"{symbol} all timeframes")

# ---------- TRAINED MODEL ----------
def history(symbol):
    end, parts = int(time.time()), []
    for _ in range(PAGES):
        start = end - 1800 * 2000
        part = kline(symbol, "Min30", start, end)
        if part is None:
            break
        parts.append(part)
        end = start - 1
    if not parts:
        return None
    df = pd.concat(parts).drop_duplicates("time").sort_values("time")
    df = df[df["time"] + 1800 <= time.time()].reset_index(drop=True)
    return df if len(df) > 1100 else None

def features(df, btc):
    c = df["close"]
    ema = {n: c.ewm(span=n, adjust=False).mean() for n in (6, 20, 50, 160, 960)}
    rsi, atr = rsi_atr(df)
    f = pd.DataFrame({
        "rsi": rsi,
        "c_e20": (c - ema[20]) / atr,
        "e6_e20": (ema[6] - ema[20]) / atr,
        "e20_e50": (ema[20] - ema[50]) / atr,
        "trend4h": (c - ema[160]) / atr,
        "trend1d": (c - ema[960]) / atr,
        "atr_pct": atr / c,
        "ret24": c.pct_change(48),
        "vol_break": (df["vol"] / df["vol"].rolling(20).mean()).shift(1),
        "body_break": ((df["open"] - c) / atr).shift(1),
    })
    b = btc.set_index("time")["close"]
    f["btc_ret"] = df["time"].map(b.pct_change(48))
    f["btc_trend"] = df["time"].map(b / b.ewm(span=160, adjust=False).mean() - 1)
    return f.replace([np.inf, -np.inf], np.nan), atr

def signals(df):
    o, c = df["open"], df["close"]
    sup = df["low"].rolling(SUPPORT_BARS).min().shift(1)
    brk = (c < o) & (c < sup) & (c < c.ewm(span=20, adjust=False).mean())
    out, last = [], -10
    for i in np.flatnonzero(brk.values):
        if i + 1 < len(df) and i - last >= 3 and c.iloc[i + 1] < sup.iloc[i]:
            out.append((i + 1, sup.iloc[i]))
            last = i
    return out

def label(df, atr, j):
    """1 = short TP (1.5 ATR) hit before SL (1.5 ATR) within 24 hours."""
    entry, a = df["close"].iloc[j], atr.iloc[j]
    for h, l in zip(df["high"].values[j + 1:j + 1 + HORIZON],
                    df["low"].values[j + 1:j + 1 + HORIZON]):
        if h >= entry + 1.5 * a:
            return 0
        if l <= entry - 1.5 * a:
            return 1
    return 0

def ai_check(mine):
    tick = get_json(f"{BASE}/ticker")
    btc = history("BTC_USDT")
    if not tick or btc is None:
        raise RuntimeError("MEXC data did not load")
    skip = {"XAU", "XAUT", "SILVER", "USOIL", "UKOIL"}
    liquid = [t["symbol"] for t in
              sorted(tick, key=lambda t: float(t.get("amount24") or 0), reverse=True)
              if t["symbol"].endswith("_USDT") and "STOCK" not in t["symbol"]
              and t["symbol"].split("_")[0] not in skip]

    store, rows = {}, []
    for sym in dict.fromkeys(liquid[:TRAIN_PAIRS] + mine):
        df = history(sym)
        if df is None:
            continue
        f, atr = features(df, btc)
        sig = signals(df)
        store[sym] = (df, f, atr, sig)
        for j, _ in sig:
            if j >= 960 and j + HORIZON < len(df):
                row = f.iloc[j].to_dict()
                row.update(t=df["time"].iloc[j], y=label(df, atr, j))
                rows.append(row)

    data = pd.DataFrame(rows).dropna()
    if len(data) < 1000:
        raise RuntimeError("Not enough training data")
    cols = [k for k in data.columns if k not in ("t", "y")]
    cut = data["t"].quantile(0.7)
    train = data[data["t"] < cut - HORIZON * 1800]
    test = data[data["t"] >= cut]
    model = RandomForestClassifier(n_estimators=400, min_samples_leaf=40,
                                   n_jobs=-1, random_state=1)
    model.fit(train[cols], train["y"])
    prob = model.predict_proba(test[cols])[:, 1]
    y = test["y"].values
    acc = np.mean((prob >= 0.5) == y) * 100
    guess = max(y.mean(), 1 - y.mean()) * 100
    strong = prob >= 0.6
    strong_txt = (f"{y[strong].mean() * 100:.1f}% wins on {strong.sum()} signals"
                  if strong.sum() >= 20 else "too few signals to judge")
    say(f"AI TEST REPORT (unseen newer data)\n"
        f"Train: {len(train)} | Test: {len(test)} signals\n"
        f"Accuracy: {acc:.1f}%\nSimple guessing: {guess:.1f}%\n"
        f"All breakdowns win rate: {y.mean() * 100:.1f}%\n"
        f"AI score 60%+: {strong_txt}" +
        ("\n⚠️ Model is not clearly better than guessing." if acc < guess + 3 else ""))

    for sym in mine:
        if sym not in store:
            say(f"{sym}: not enough history for AI.")
            continue
        df, f, atr, sig = store[sym]
        live_sig = None
        if sig:
            j, sup = sig[-1]
            if len(df) - 1 - j < 48 and (df["close"].iloc[j:] < sup).all():
                live_sig = j
        if live_sig is None:
            say(f"{sym}: no active confirmed breakdown. AI: NO TRADE.")
            continue
        j = live_sig
        x = f.iloc[[j]][cols]
        if x.isna().any(axis=1).iloc[0]:
            say(f"{sym}: AI features incomplete.")
            continue
        p = model.predict_proba(x)[0, 1] * 100
        age = len(df) - 1 - j
        entry, a = df["close"].iloc[j], atr.iloc[j]
        note = "\n⚠️ Old signal, don't chase." if age > 4 else ""
        say(f"AI CHECK: {sym}\nScore: {p:.0f}% (estimate, not a guarantee)\n"
            f"Signal age: {age * 30} min\nSignal entry: {entry:.8g}\n"
            f"SL: {entry + 1.5 * a:.8g}\nTP: {entry - 1.5 * a:.8g}{note}")

# ---------- RUN ----------
def to_symbol(name):
    base = re.sub(r"[^A-Z0-9]", "", name.replace(".P", ""))
    base = base[:-4] if base.endswith("USDT") else base
    return f"{base}_USDT"

def main():
    names = [p for p in re.split(r"[,\s]+", os.environ.get("PAIRS", "").upper()) if p]
    if not names:
        raise RuntimeError("No pairs entered")
    contracts = get_json(f"{BASE}/detail")
    if not contracts:
        raise RuntimeError("MEXC contract list did not load")
    valid = {c["symbol"] for c in contracts if c.get("state") == 0}
    mine = []
    for name in names:
        symbol = to_symbol(name)
        if symbol in valid:
            mine.append(symbol)
        else:
            say(f"{name}: pair not found on MEXC futures.")
    mine = list(dict.fromkeys(mine))
    if not mine:
        return
    for symbol in mine:
        print("Checking", symbol)
        analyze(symbol)
    try:
        ai_check(mine)
    except Exception as e:
        print("AI error:", e)
        say(f"AI part failed: {type(e).__name__}. Chart report above is still valid.")
        raise

if __name__ == "__main__":
    main()
