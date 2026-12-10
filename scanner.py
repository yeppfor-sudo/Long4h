# ============================================================
# Multi-CEX Perpetual (Crypto) 2H Scanner  (+ 1D real-time chart)
# Pattern: big downtrend -> base under EMA 6/12/20 (arrow candles)
#          -> bullish flip above all EMAs (like EDGEUSDT)
# Output : 2H chart + 1D chart per hit -> Telegram photos
# Dedup  : same coin alerted once per 24h (across ALL exchanges)
# Fix    : always request latest candles (since=) + stale-data check
# ============================================================
import os, sys, json, time, warnings
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings("ignore")

import ccxt, numpy as np, pandas as pd, requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- SETTINGS ----------------
EXCHANGES = ["binanceusdm", "bybit", "okx", "gate", "bitget", "mexc",
             "kucoinfutures", "htx", "bingx", "phemex"]   # priority order
INCLUDE_LIVE_CANDLE   = True
CANDLES_SHOW          = 130
DROP_LOOKBACK         = 150
MIN_DROP_PCT          = 25
MIN_BOUNCE_PCT        = 4
MIN_BASE_BARS         = 8
MIN_BARS_SINCE_ARROW  = 1
MAX_BARS_SINCE_ARROW  = 10
CONVERGE_PCT          = 2.0
CONVERGE_LOOKBACK     = 40
MAX_EXT_FROM_EMA20    = 10
WORKERS               = 8
COOLDOWN_HOURS        = 24
STATE_FILE            = "state.json"
OUT_DIR               = "charts"
LABEL_TZ              = "Asia/Karachi"
GREEN, RED = "#0DA668", "#F5475B"
C6, C12, C20 = "#E58AD8", "#F5A133", "#7A4DFF"

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TG_CHAT  = os.environ.get("TELEGRAM_CHAT_ID", "")

TF_MS = {"1h": 3600 * 1000, "2h": 2 * 3600 * 1000, "1d": 24 * 3600 * 1000}

# Stock tickers listed as perps (excluded, crypto only). Edit freely.
STOCK_BASES = {"TSLA","NVDA","AAPL","MSFT","GOOGL","GOOG","AMZN","META","COIN","MSTR","HOOD",
               "AMD","NFLX","PLTR","CRCL","INTC","BABA","SPY","QQQ","ORCL","AVGO","TSM","MU",
               "UBER","DIS","PYPL","SHOP","SNOW","ARM","SMCI","GME","AMC","BA","JPM","V","MA"}

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- STATE (24h dedup) ----------------
def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}

def save_state(st):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=COOLDOWN_HOURS * 2)
    st = {k: v for k, v in st.items() if datetime.fromisoformat(v) > cutoff}
    with open(STATE_FILE, "w") as f:
        json.dump(st, f, indent=1)

def recently_sent(st, base):
    v = st.get(base)
    if not v:
        return False
    return datetime.now(timezone.utc) - datetime.fromisoformat(v) < timedelta(hours=COOLDOWN_HOURS)

# ---------------- TELEGRAM ----------------
def tg_photo(path, caption=""):
    if not TG_TOKEN or not TG_CHAT:
        print("  (Telegram secrets missing, photo not sent)")
        return False
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto"
    for _ in range(3):
        try:
            with open(path, "rb") as f:
                r = requests.post(url, data={"chat_id": TG_CHAT, "caption": caption[:1000]},
                                  files={"photo": f}, timeout=60)
            if r.status_code == 200:
                return True
            if r.status_code == 429:
                time.sleep(r.json().get("parameters", {}).get("retry_after", 5) + 1)
                continue
            print("  Telegram error:", r.status_code, r.text[:200])
        except Exception as e:
            print("  Telegram exception:", e)
        time.sleep(2)
    return False

# ---------------- DATA ----------------
def fetch_raw(ex, sym, tf, limit):
    """Always ask for the LATEST candles by passing since (fixes KuCoin returning old data)."""
    for _ in range(3):
        try:
            since = int(time.time() * 1000) - (limit + 2) * TF_MS[tf]
            return ex.fetch_ohlcv(sym, tf, since=since, limit=limit)
        except Exception:
            time.sleep(1)
    return None

def to_df(o):
    d = pd.DataFrame(o, columns=["t", "open", "high", "low", "close", "volume"])
    d.index = pd.to_datetime(d["t"], unit="ms", utc=True)
    d = d[~d.index.duplicated(keep="last")].drop(columns="t").sort_index()
    return d

def is_fresh(df, tf):
    """Last candle must be recent, otherwise the data is stale and must be ignored."""
    age = datetime.now(timezone.utc) - df.index[-1].to_pydatetime()
    return age <= timedelta(milliseconds=TF_MS[tf] * 2.5)

def fetch_2h(ex, sym):
    if "2h" in (ex.timeframes or {}):
        o = fetch_raw(ex, sym, "2h", 200)
        if not o or len(o) < 90:
            return None, None
        r = to_df(o)
        if not is_fresh(r, "2h"):
            return None, None
    else:
        o = fetch_raw(ex, sym, "1h", 500)
        if not o or len(o) < 180:
            return None, None
        d = to_df(o)
        if not is_fresh(d, "1h"):
            return None, None
        r = d.resample("2h", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    if not INCLUDE_LIVE_CANDLE and len(r) and r.index[-1] + timedelta(hours=2) > datetime.now(timezone.utc):
        r = r.iloc[:-1]
    if len(r) < 90:
        return None, None
    chg24 = (r.close.iloc[-1] / r.close.iloc[-13] - 1) * 100 if len(r) > 13 else 0.0
    return r, chg24

def fetch_1d(ex, sym):
    o = fetch_raw(ex, sym, "1d", 200)
    if not o or len(o) < 20:
        return None
    d = to_df(o)
    if not is_fresh(d, "1d"):
        return None
    return d

def add_emas(df):
    c = df["close"]
    return (c.ewm(span=6, adjust=False).mean(),
            c.ewm(span=12, adjust=False).mean(),
            c.ewm(span=20, adjust=False).mean())

# ---------------- PATTERN ----------------
def analyze(df):
    n = len(df)
    if n < 80:
        return None
    e6, e12, e20 = add_emas(df)
    c = df["close"].values
    a6, a12, a20 = e6.values, e12.values, e20.values

    if not (c[-1] > a6[-1] > a12[-1] > a20[-1]):
        return None
    if a20[-1] < a20[-4] or a6[-1] < a6[-3]:
        return None
    ext = (c[-1] / a20[-1] - 1) * 100
    if ext > MAX_EXT_FROM_EMA20:
        return None

    below = np.where(c < a20)[0]
    if len(below) == 0:
        return None
    ai = int(below[-1])
    since = n - 1 - ai
    if not (MIN_BARS_SINCE_ARROW <= since <= MAX_BARS_SINCE_ARROW):
        return None

    lo_i = max(0, n - DROP_LOOKBACK)
    hi = df["high"].values
    lw = df["low"].values
    h_pos = lo_i + int(np.argmax(hi[lo_i:ai + 1]))
    l_pos = h_pos + int(np.argmin(lw[h_pos:]))
    drop = (hi[h_pos] - lw[l_pos]) / hi[h_pos] * 100
    if drop < MIN_DROP_PCT:
        return None
    if l_pos > ai - MIN_BASE_BARS:
        return None
    if a20[l_pos] >= a20[h_pos]:
        return None
    bounce = (c[-1] / lw[l_pos] - 1) * 100
    if bounce < MIN_BOUNCE_PCT:
        return None

    s = max(0, ai - CONVERGE_LOOKBACK)
    stack = np.vstack([a6[s:], a12[s:], a20[s:]])
    spread = (stack.max(0) - stack.min(0)) / np.array(c[s:]) * 100
    if spread.min() > CONVERGE_PCT:
        return None

    return dict(ai=ai, since=since, drop=drop, bounce=bounce, ext=ext,
                squeeze=float(spread.min()))

# ---------------- CHART ----------------
def fmt(p):
    d = max(2, 3 - int(np.floor(np.log10(abs(p))))) if p else 4
    return f"{p:.{d}f}"

def draw(exname, base, df, chg24, info, tf="2h"):
    e6, e12, e20 = add_emas(df)
    vm5 = df["volume"].rolling(5).mean()
    vm10 = df["volume"].rolling(10).mean()
    k = min(CANDLES_SHOW, len(df))
    d = df.iloc[-k:]
    x = np.arange(k)

    fig = plt.figure(figsize=(7.2, 9.6), dpi=110, facecolor="white")
    ax = fig.add_axes([0.02, 0.27, 0.86, 0.52], facecolor="white")
    axv = fig.add_axes([0.02, 0.10, 0.86, 0.15], facecolor="white", sharex=ax)

    o, h, l, c = d.open.values, d.high.values, d.low.values, d.close.values
    col = np.where(c >= o, GREEN, RED)
    ax.vlines(x, l, h, colors=col, linewidth=1)
    ax.bar(x, np.where(abs(c - o) < 1e-12, (h.max() - l.min()) * 0.0008, c - o), bottom=o,
           width=0.7, color=col, linewidth=0)
    ax.plot(x, e6.iloc[-k:].values, color=C6, lw=1.2)
    ax.plot(x, e12.iloc[-k:].values, color=C12, lw=1.2)
    ax.plot(x, e20.iloc[-k:].values, color=C20, lw=1.2)

    rng = h.max() - l.min()
    if tf == "2h" and info is not None:
        ai_local = info["ai"] - (len(df) - k)
        if 0 <= ai_local < k:
            ax.annotate("", xy=(ai_local, l[ai_local] - rng * 0.012),
                        xytext=(ai_local - 5, l[ai_local] - rng * 0.09),
                        arrowprops=dict(arrowstyle="-|>", color="#1E6FFF", lw=2.6))
    ax.set_ylim(l.min() - rng * 0.12, h.max() + rng * 0.08)
    ax.set_xlim(-1, k + 6)

    now = datetime.now(timezone.utc)
    if tf == "1d":
        nxt = df.index[-1].to_pydatetime() + timedelta(days=1)
        rem = max(0, int((nxt - now).total_seconds()))
    else:
        nxt = (now.replace(minute=0, second=0, microsecond=0)
               - timedelta(hours=now.hour % 2) + timedelta(hours=2))
        rem = int((nxt - now).total_seconds())
    cd = f"{rem // 3600:02d}:{(rem % 3600) // 60:02d}:{rem % 60:02d}"
    ax.axhline(c[-1], color=GREEN, ls="--", lw=0.9, alpha=0.8)
    ax.text(1.005, c[-1], f"{fmt(c[-1])}\n{cd}", transform=ax.get_yaxis_transform(),
            fontsize=8.5, color=GREEN, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GREEN))

    ax.grid(color="#EEEEEE", lw=0.8)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelsize=8, colors="#999999", length=0)
    plt.setp(ax.get_xticklabels(), visible=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.5, 0.5, exname.upper(), transform=ax.transAxes, fontsize=40, color="#EDEDED",
            ha="center", va="center", weight="bold", zorder=0)

    axv.bar(x, d.volume.values, width=0.7, color=col, alpha=0.55, linewidth=0)
    axv.plot(x, vm5.iloc[-k:].values, color="#F3A6F0", lw=1)
    axv.plot(x, vm10.iloc[-k:].values, color="#7CC4FF", lw=1)
    axv.grid(color="#EEEEEE", lw=0.8)
    axv.yaxis.tick_right()
    axv.tick_params(axis="y", labelsize=7, colors="#999999", length=0)
    for sp in axv.spines.values():
        sp.set_visible(False)
    idx_local = d.index.tz_convert(LABEL_TZ)
    ticks = np.linspace(0, k - 1, 4).astype(int)
    axv.set_xticks(ticks)
    date_fmt = "%Y-%m-%d" if tf == "1d" else "%m-%d %H:%M"
    axv.set_xticklabels([idx_local[i].strftime(date_fmt) for i in ticks], fontsize=8, color="#888888")
    axv.tick_params(axis="x", length=0)

    tf_label = "1D" if tf == "1d" else "2h"
    fig.text(0.04, 0.955, f"{base}USDT", fontsize=17, weight="bold")
    fig.text(0.04 + 0.022 * len(base) + 0.13, 0.958, f"Perpetual {tf_label}  [{exname}]",
             fontsize=10, color="#555555")
    fig.text(0.04, 0.905, fmt(c[-1]), fontsize=22, weight="bold", color=GREEN if chg24 >= 0 else RED)
    fig.text(0.30, 0.912, f"{chg24:+.2f}% (24h)", fontsize=11, color=GREEN if chg24 >= 0 else RED)
    if tf == "2h" and info is not None:
        fig.text(0.55, 0.915, f"Drop {info['drop']:.0f}%  |  Bounce {info['bounce']:.1f}%", fontsize=9, color="#444444")
        fig.text(0.55, 0.893, f"Arrow candle: {info['since']} bars ago", fontsize=9, color="#444444")
    fig.text(0.04, 0.83, f"EMA6:{fmt(e6.iloc[-1])}", fontsize=9, color=C6)
    fig.text(0.30, 0.83, f"EMA12:{fmt(e12.iloc[-1])}", fontsize=9, color=C12)
    fig.text(0.58, 0.83, f"EMA20:{fmt(e20.iloc[-1])}", fontsize=9, color=C20)
    fig.text(0.04, 0.03, f"Scanned (UTC): {now:%Y-%m-%d %H:%M:%S}", fontsize=8, color="#888888")

    path = f"{OUT_DIR}/{exname}_{base}_{tf}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path

# ---------------- SCAN ----------------
def load_exchange(name):
    if not hasattr(ccxt, name):
        print(f"[{name}] not available in this ccxt version, skipped")
        return None, None, []
    try:
        ex = getattr(ccxt, name)({"enableRateLimit": True, "options": {"defaultType": "swap"}})
        markets = ex.load_markets()
        syms = []
        for s, m in markets.items():
            if not (m.get("swap") and m.get("linear")):
                continue
            if m.get("quote") not in ("USDT",) or m.get("settle") not in (None, "USDT"):
                continue
            if not m.get("active", True):
                continue
            if m.get("base") in STOCK_BASES:
                continue
            syms.append(s)
        return ex, markets, syms
    except Exception as e:
        print(f"[{name}] skipped: {type(e).__name__}: {str(e)[:120]}")
        return None, None, []

def work(ex, sym):
    try:
        df, chg = fetch_2h(ex, sym)
        if df is None:
            return None
        info = analyze(df)
        return (sym, df, chg, info) if info else None
    except Exception:
        return None

def main():
    state = load_state()
    seen_this_run = set()
    total_sent = 0
    t0 = time.time()

    for name in EXCHANGES:
        ex, markets, syms = load_exchange(name)
        if not syms:
            continue
        todo = []
        for s in syms:
            b = markets[s]["base"]
            if recently_sent(state, b) or b in seen_this_run:
                continue
            todo.append(s)
        print(f"[{name}] {len(syms)} crypto perps, scanning {len(todo)} ...")

        hits = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = [pool.submit(work, ex, s) for s in todo]
            for f in as_completed(futs):
                r = f.result()
                if r:
                    hits.append(r)
        hits.sort(key=lambda r: (r[3]["since"], -r[3]["drop"]))
        print(f"[{name}] {len(hits)} matches")

        for sym, df, chg, info in hits:
            base = markets[sym]["base"]
            if recently_sent(state, base) or base in seen_this_run:
                continue
            seen_this_run.add(base)
            try:
                p2 = draw(name, base, df, chg, info, tf="2h")
                cap = (f"{base}USDT  [{name}]\nDrop {info['drop']:.0f}% | Bounce {info['bounce']:.1f}% | "
                       f"Arrow {info['since']} bars ago | Squeeze {info['squeeze']:.2f}%")
                ok = tg_photo(p2, cap)
                d1 = fetch_1d(ex, sym)
                if d1 is not None:
                    p1 = draw(name, base, d1, chg, None, tf="1d")
                    tg_photo(p1, f"{base}USDT 1D [{name}]")
                if ok:
                    state[base] = datetime.now(timezone.utc).isoformat()
                    save_state(state)
                    total_sent += 1
                    print(f"  sent {base}USDT ({name})")
                time.sleep(1)
            except Exception as e:
                print(f"  failed {base}: {e}")

    save_state(state)
    print(f"\nDone in {time.time() - t0:.0f}s. {total_sent} alerts sent.")

if __name__ == "__main__":
    main()
