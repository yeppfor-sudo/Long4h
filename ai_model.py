# Trained ML check for 30M breakdowns -> Telegram
import os, re, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from scanner import tg, get_json, BASE

SUPPORT_BARS, HORIZON, PAGES, TRAIN_PAIRS = 10, 48, 3, 60

def history(symbol):
    end, parts = int(time.time()), []
    for _ in range(PAGES):
        start = end - 1800 * 2000
        d = get_json(f"{BASE}/kline/{symbol}",
                     {"interval": "Min30", "start": start, "end": end})
        if not d or not d.get("time"):
            break
        parts.append(pd.DataFrame(
            {k: d[k] for k in ["time", "open", "high", "low", "close", "vol"]}))
        end = start - 1
    if not parts:
        return None
    df = pd.concat(parts).astype(float).drop_duplicates("time").sort_values("time")
    df = df[df["time"] + 1800 <= time.time()].reset_index(drop=True)
    return df if len(df) > 1100 else None

def features(df, btc):
    c = df["close"]
    ema = {n: c.ewm(span=n, adjust=False).mean() for n in (6, 20, 50, 160, 960)}
    prev = c.shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f = pd.DataFrame({
        "rsi": 100 * up / (up + down),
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
    """Confirmation candle index for each 30M breakdown."""
    o, c = df["open"], df["close"]
    sup = df["low"].rolling(SUPPORT_BARS).min().shift(1)
    e20 = c.ewm(span=20, adjust=False).mean()
    brk = (c < o) & (c < sup) & (c < e20)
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

def to_symbol(name):
    base = re.sub(r"[^A-Z0-9]", "", name.replace(".P", ""))
    base = base[:-4] if base.endswith("USDT") else base
    return f"{base}_USDT"

def main():
    mine = [to_symbol(p) for p in
            re.split(r"[,\s]+", os.environ.get("PAIRS", "").upper()) if p]
    tick = get_json(f"{BASE}/ticker")
    btc = history("BTC_USDT")
    if not tick or btc is None:
        raise RuntimeError("MEXC data did not load")
    liquid = [t["symbol"] for t in
              sorted(tick, key=lambda t: float(t.get("amount24") or 0), reverse=True)
              if t["symbol"].endswith("_USDT") and "STOCK" not in t["symbol"]
              and t["symbol"].split("_")[0] not in {"XAU", "XAUT", "SILVER", "USOIL", "UKOIL"}]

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

    tg("sendMessage", {"text":
        f"AI TEST REPORT (unseen newer data)\n"
        f"Train: {len(train)} | Test: {len(test)} signals\n"
        f"Accuracy: {acc:.1f}%\nSimple guessing: {guess:.1f}%\n"
        f"All breakdowns win rate: {y.mean() * 100:.1f}%\n"
        f"AI score 60%+: {strong_txt}\n"
        + ("⚠️ Model is not clearly better than guessing." if acc < guess + 3 else "")})

    for sym in mine:
        if sym not in store:
            tg("sendMessage", {"text": f"{sym}: not enough history for AI."})
            continue
        df, f, atr, sig = store[sym]
        live_sig = None
        if sig:
            j, sup = sig[-1]
            if len(df) - 1 - j < 48 and (df["close"].iloc[j:] < sup).all():
                live_sig = j
        if live_sig is None:
            tg("sendMessage", {"text": f"{sym}: no active confirmed breakdown. AI: NO TRADE."})
            continue
        j = live_sig
        age = len(df) - 1 - j
        x = f.iloc[[j]][cols]
        if x.isna().any(axis=1).iloc[0]:
            tg("sendMessage", {"text": f"{sym}: AI features incomplete."})
            continue
        p = model.predict_proba(x)[0, 1] * 100
        entry, a = df["close"].iloc[j], atr.iloc[j]
        note = "\n⚠️ Old signal, don't chase." if age > 4 else ""
        tg("sendMessage", {"text":
            f"AI CHECK: {sym}\nScore: {p:.0f}% (model estimate, not a guarantee)\n"
            f"Signal age: {age * 30} min\nSignal entry: {entry:.8g}\n"
            f"SL: {entry + 1.5 * a:.8g}\nTP: {entry - 1.5 * a:.8g}{note}"})

if __name__ == "__main__":
    main()
