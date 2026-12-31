# MEXC: Daily Top 15 (last 2 days) + Confirmed Minute-TF Breakdown -> Telegram
import os, time, threading, requests
from io import BytesIO
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from concurrent.futures import ThreadPoolExecutor

# ---------- SETTINGS ----------
TF_MIN = 30         # 1, 5, 15, 30 or 60
TOP_N = 15
DAYS = 2
SUPPORT_BARS = 10
RECENT_HOURS = 24

TF = f"{TF_MIN}M"
INTERVAL = f"Min{TF_MIN}"
TF_SEC = TF_MIN * 60
RECENT_BARS = RECENT_HOURS * 60 // TF_MIN
BASE = "https://contract.mexc.com/api/v1/contract"
BOT = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT = os.environ["TELEGRAM_CHAT_ID"]

# ---------- TELEGRAM ----------
def tg(method, data, files=None):
    for attempt in range(5):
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

# ---------- MEXC API ----------
lock = threading.Lock()
last_call = [0.0]

def get_json(url, params=None):
    for attempt in range(5):
        with lock:
            wait = 0.12 - (time.time() - last_call[0])
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.time()
        try:
            r = requests.get(url, params=params, timeout=20).json()
            if r.get("success"):
                return r["data"]
        except Exception:
            pass
        time.sleep(1 + attempt)
    return None

def get_symbols():
    data = get_json(f"{BASE}/detail")
    if not data:
        raise RuntimeError("MEXC contract list did not load.")
    bad_words = ["stock", "forex", "commodit", "metal", "indices", "etf"]
    bad_bases = {"XAU", "XAG", "SILVER", "GOLD", "USOIL", "UKOIL",
                 "NAS100", "SPX500", "US30", "EUR", "GBP", "JPY"}
    symbols = []
    for c in data:
        s = c.get("symbol", "")
        tags = " ".join(map(str, c.get("conceptPlate") or [])).lower()
        if c.get("quoteCoin") != "USDT" or c.get("state") != 0:
            continue
        if "STOCK" in s or s.split("_")[0] in bad_bases:
            continue
        if any(w in tags for w in bad_words):
            continue
        symbols.append(s)
    return symbols

def klines(symbol, interval, seconds, bars):
    end = int(time.time())
    d = get_json(f"{BASE}/kline/{symbol}",
                 {"interval": interval, "start": end - seconds * bars, "end": end})
    if not d or not d.get("time"):
        return None
    df = pd.DataFrame({k: d[k] for k in ["time", "open", "high", "low", "close", "vol"]})
    df = df.astype(float).sort_values("time")
    df.index = pd.to_datetime(df["time"], unit="s")
    return df

def add_ema(df):
    for n in (6, 12, 20):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()
    return df

def daily_data(symbol):
    df = klines(symbol, "Day1", 86400, 150)
    if df is None:
        return None
    now = time.time()
    df = df[df["time"] + 86400 <= now]
    if len(df) < 2 or now - df["time"].iloc[-1] > 3 * 86400:
        return None
    return symbol, add_ema(df.copy())

def minute_data(symbol):
    df = klines(symbol, INTERVAL, TF_SEC, min(RECENT_BARS + 300, 2000))
    if df is None:
        return None
    df = df[df["time"] + TF_SEC <= time.time()]
    return add_ema(df.copy()) if len(df) >= 60 else None

# ---------- BREAKDOWN LOGIC ----------
def find_breakdown(m):
    o, l, c = m["open"].values, m["low"].values, m["close"].values
    e20 = m["ema20"].values
    n = len(m)
    first = max(SUPPORT_BARS, n - RECENT_BARS)
    for i in range(n - 2, first - 1, -1):
        support = l[i - SUPPORT_BARS:i].min()
        if (c[i] < o[i] and c[i] < support and c[i] < e20[i]
                and np.all(c[i + 1:] < support)):
            return i, support
    return None

# ---------- CHART ----------
def draw(ax, axv, df, title, level=None, mark=None, bars=90):
    if mark is not None:
        bars = max(bars, len(df) - mark + 30)
    start = max(0, len(df) - bars)
    d = df.iloc[start:]
    x = np.arange(len(d))
    colors = np.where(d["close"] >= d["open"], "#00B897", "#F6465D")
    ax.vlines(x, d["low"], d["high"], color=colors, linewidth=1)
    height = (d["close"] - d["open"]).abs()
    height = np.maximum(height, d["close"] * 0.0003)
    ax.bar(x, height, bottom=d[["open", "close"]].min(axis=1), color=colors, width=0.7)
    for n, col in ((6, "#F0B90B"), (12, "#E84FA0"), (20, "#7B61FF")):
        ax.plot(x, d[f"ema{n}"], color=col, linewidth=1, label=f"EMA{n}")
    if level is not None:
        ax.axhline(level, color="black", linestyle="--", linewidth=1, label="Broken support")
    if mark is not None and mark >= start:
        j = mark - start
        ax.annotate("Breakdown", xy=(j, d["high"].iloc[j]), xytext=(0, 30),
                    textcoords="offset points", ha="center", color="#F6465D",
                    arrowprops=dict(arrowstyle="->", color="#F6465D"))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    axv.bar(x, d["vol"], color=colors, width=0.7)
    step = max(1, len(d) // 6)
    labels = (d.index + pd.Timedelta(hours=5)).strftime("%d %b %H:%M")
    for a in (ax, axv):
        a.grid(color="#EEEEEE")
        a.yaxis.tick_right()
        a.set_xlim(-1, len(d) + 1)
        a.set_xticks(x[::step])
    ax.set_xticklabels([])
    axv.set_xticklabels(labels[::step], fontsize=8)

# ---------- SCAN ----------
def main():
    symbols = get_symbols()
    print(f"Scanning {len(symbols)} pairs...")
    with ThreadPoolExecutor(6) as ex:
        daily = dict(r for r in ex.map(daily_data, symbols) if r)
    print(f"Daily data loaded: {len(daily)}/{len(symbols)}")
    if not daily:
        raise RuntimeError("No daily data.")

    pct = pd.DataFrame({s: df["close"].pct_change() * 100
                        for s, df in daily.items()}).sort_index()
    hits = {}
    for day in pct.index[-DAYS:]:
        best = pct.loc[day].dropna().nlargest(TOP_N)
        for rank, (sym, gain) in enumerate(best.items(), 1):
            hits.setdefault(sym, []).append((day, gain, rank))

    candidates = list(hits)
    with ThreadPoolExecutor(6) as ex:
        minute = dict(zip(candidates, ex.map(minute_data, candidates)))

    rows, found = [], []
    for sym in candidates:
        m = minute[sym]
        res = find_breakdown(m) if m is not None else None
        status = "CONFIRMED" if res else ("No" if m is not None else "No data")
        dates = ", ".join((d + pd.Timedelta(hours=8)).strftime("%d/%m")
                          for d, _, _ in hits[sym])
        times = len(hits[sym])
        best_rank = min(r for _, _, r in hits[sym])
        best_gain = max(g for _, g, _ in hits[sym])
        rows.append([sym, times, best_rank, f"{best_gain:+.1f}%", dates, status])
        if res:
            found.append((sym, times, best_rank, dates, daily[sym], m, res[0], res[1]))

    cols = ["Pair", "Times", "Best Rank", "Best Day", "Top 15 Dates", f"{TF} Breakdown"]
    table = pd.DataFrame(rows, columns=cols).sort_values(
        [f"{TF} Breakdown", "Times", "Best Rank"], ascending=[True, False, True])
    found.sort(key=lambda f: f[5].index[f[6]], reverse=True)
    print(table.to_string(index=False))

    now_pk = pd.Timestamp.now(tz="Asia/Karachi")
    tg("sendMessage", {"text": f"MEXC {TF} Breakdown Scan\n{now_pk:%d %b %H:%M} PKT\n"
                               f"Candidates: {len(candidates)} | Confirmed: {len(found)}"})

    pdf_name = f"MEXC_{TF}_Breakdown_{now_pk:%Y%m%d_%H%M}.pdf"
    with PdfPages(pdf_name) as pdf:
        for p in range(0, len(table), 30):
            part = table.iloc[p:p + 30]
            fig, ax = plt.subplots(figsize=(11, 11))
            ax.axis("off")
            ax.set_title(f"Daily Top {TOP_N} in last {DAYS} days - "
                         f"{len(found)} confirmed {TF} breakdowns", fontweight="bold")
            t = ax.table(cellText=part.values, colLabels=cols, loc="upper center",
                         cellLoc="center",
                         colWidths=[0.20, 0.08, 0.12, 0.12, 0.28, 0.20])
            t.auto_set_font_size(False)
            t.set_fontsize(8)
            t.scale(1, 1.5)
            pdf.savefig(fig)
            plt.close(fig)

        for sym, times, best_rank, dates, d1, m, i, level in found:
            fig, axes = plt.subplots(4, 1, figsize=(11, 14), constrained_layout=True,
                                     gridspec_kw={"height_ratios": [3, 1, 3, 1]})
            when = m.index[i] + pd.Timedelta(hours=5, minutes=TF_MIN)
            draw(axes[0], axes[1], m,
                 f"{sym} | {TF} | Breakdown close {when:%d %b %H:%M} PKT",
                 level=level, mark=i)
            draw(axes[2], axes[3], d1,
                 f"{sym} | 1D | Top {TOP_N}: {times}x ({dates}), best rank #{best_rank}")
            pdf.savefig(fig)
            img = BytesIO()
            fig.savefig(img, format="png", dpi=110)
            plt.close(fig)
            tg("sendPhoto",
               {"caption": f"🔻 {sym} {TF} breakdown\nClose: {when:%d %b %H:%M} PKT\n"
                           f"Broken support: {level:.8g}\nLast price: {m['close'].iloc[-1]:.8g}"},
               files={"photo": (f"{sym}.png", img.getvalue())})

    with open(pdf_name, "rb") as f:
        tg("sendDocument", {"caption": "Full PDF report"},
           files={"document": (pdf_name, f.read())})

if __name__ == "__main__":
    main()
