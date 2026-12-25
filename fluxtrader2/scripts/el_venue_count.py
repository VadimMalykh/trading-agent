# Decision EL (2026-12-25), step (ii): what OTHER venues' US stock perpetuals traded on the weekends R109 read — DOLLARS ONLY.
# Run where the exchanges resolve (the serve host; standard library only, writes under its own folder):
#     python3 el_venue_count.py one  <overlap.json> <outdir>     # one name x one weekend a venue: the page's shape, no table
#     python3 el_venue_count.py run  <overlap.json> <outdir>     # the fetch (resumable: a cell on disk is not asked again)
#     python3 el_venue_count.py table <outdir>                   # the words, PLAN P8 (cclxxiii) — fixed before any bar was fetched
#     python3 el_venue_count.py selftest
# LABEL-FREE: of every bar only its opening time and its volume are kept. Where a venue serves volume in units of the stock
# (Hyperliquid, Kraken, Lighter if so) the bar's OWN close turns it into dollars inside `usd()` and is dropped there — a level
# of one bar, never a difference of two. No move, no premium, no return is computed anywhere in this file.
# Nothing at or after 2026-09-15 00:00 UTC is asked for (asserted in `window`): F6's days are not this step's.
import json, os, sys, time, urllib.request, urllib.error, datetime as dt, statistics as st

UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
F6 = dt.datetime(2026, 9, 15, tzinfo=dt.timezone.utc)
# R109's 18 weekends (closures from 2026-05-16, reopening before 2026-09-15) less its four holiday-joined ones
# (05-23 Memorial Day, 06-20 Juneteenth's Friday, 07-04, 09-05 Labor Day): the 14 PLAIN weekends, all in New York's summer time,
# so the reopening is Monday 00:00 UTC, R109's entry bar opens Sunday 22:00 UTC and its exit (A) bar Monday 01:00 UTC.
SATURDAYS = ["2026-05-16", "2026-05-30", "2026-06-06", "2026-06-13", "2026-06-27", "2026-07-11", "2026-07-18", "2026-07-25",
             "2026-08-01", "2026-08-08", "2026-08-15", "2026-08-22", "2026-08-29", "2026-09-12"]
ORDER = 10_000.0          # R109's registered order
SHARE = 12                # an hour holds twelve 5m bars: an hour's dollars / 12 against the order
MIN_CELLS = 10            # R109's rule: a weekend needs n >= 10 cells
MIN_WEEKENDS = 10         # of the 14
VENUES = ["binance", "hyperliquid", "bybit", "okx", "bitget", "mexc", "gate", "kraken", "aster", "lighter"]

def window(sat: str):
    s = dt.datetime.strptime(sat, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    e = s + dt.timedelta(hours=50)                 # Saturday 00:00 -> Monday 02:00 UTC: 50 hourly bars
    assert e <= F6, "a bar of F6 would be asked for"
    return int(s.timestamp() * 1000), int(e.timestamp() * 1000)

def get(url, data=None, t=30):
    req = urllib.request.Request(url, headers=UA, data=(json.dumps(data).encode() if data is not None else None))
    with urllib.request.urlopen(req, timeout=t) as r: return json.loads(r.read())

def usd(vol, close): return float(vol) * float(close)     # the only place a price is touched

# each fetcher returns [(open_ms, dollars)] for the hourly bars opening in [a, b)
def f_binance(sym, a, b, host="https://fapi.binance.com"):
    return [(int(r[0]), float(r[7])) for r in get(f"{host}/fapi/v1/klines?symbol={sym}&interval=1h&startTime={a}&endTime={b - 1}&limit=100")]
def f_aster(sym, a, b): return f_binance(sym, a, b, "https://fapi.asterdex.com")
def f_bybit(sym, a, b):
    d = get(f"https://api.bybit.com/v5/market/kline?category=linear&symbol={sym}&interval=60&start={a}&end={b - 1}&limit=100")
    return [(int(r[0]), float(r[6])) for r in d["result"]["list"]]
def f_okx(sym, a, b):
    d = get(f"https://www.okx.com/api/v5/market/history-candles?instId={sym}&bar=1H&after={b}&before={a - 1}&limit=100")
    return [(int(r[0]), float(r[7])) for r in d["data"]]
def f_bitget(sym, a, b):
    d = get(f"https://api.bitget.com/api/v2/mix/market/history-candles?symbol={sym}&productType=USDT-FUTURES&granularity=1H&startTime={a}&endTime={b + 3_600_000}&limit=100")
    return [(int(r[0]), float(r[6])) for r in (d.get("data") or [])]      # its endTime cuts the last bar: one hour more asked, `cell` keeps the window
def f_mexc(sym, a, b):
    d = get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval=Min60&start={a // 1000}&end={b // 1000 - 1}").get("data") or {}
    return [(int(t) * 1000, float(x)) for t, x in zip(d.get("time", []), d.get("amount", []))]
def f_gate(sym, a, b):
    d = get(f"https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={sym}&interval=1h&from={a // 1000}&to={b // 1000 - 1}")
    return [(int(r["t"]) * 1000, float(r["sum"])) for r in d]
def f_kraken(sym, a, b):
    d = get(f"https://futures.kraken.com/api/charts/v1/trade/{sym}/1h?from={a // 1000}&to={b // 1000 - 1}")
    return [(int(r["time"]), usd(r["volume"], r["close"])) for r in d.get("candles", [])]
def f_hyperliquid(sym, a, b):
    d = get("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": sym, "interval": "1h", "startTime": a, "endTime": b - 1}})
    return [(int(r["t"]), usd(r["v"], r["c"])) for r in d]
def f_lighter(sym, a, b):       # sym = the market id
    d = get(f"https://mainnet.zklighter.elliot.ai/api/v1/candles?market_id={sym}&resolution=1h&start_timestamp={a}&end_timestamp={b - 1}&count_back=100")
    rows = d.get("candlesticks") or d.get("c") or []
    out = []
    for r in rows:
        t = r.get("timestamp", r.get("t")); q = r.get("volume1", r.get("V"))
        out.append((int(t), float(q)) if q is not None else (int(t), usd(r.get("volume0", r.get("v")), r.get("close", r.get("c")))))
    return out
FETCH = dict(binance=f_binance, aster=f_aster, bybit=f_bybit, okx=f_okx, bitget=f_bitget, mexc=f_mexc, gate=f_gate, kraken=f_kraken,
             hyperliquid=f_hyperliquid, lighter=f_lighter)

def cell(rows, a):
    """Saturday's dollars, the entry hour's (opens Sunday 22:00 UTC) and the exit hour's (Monday 01:00 UTC)."""
    H = 3_600_000
    rows = sorted({t: v for t, v in rows if a <= t < a + 50 * H}.items())
    g = dict(rows)
    return dict(bars=len(rows), sat=sum(v for t, v in rows if t < a + 24 * H), entry=g.get(a + 46 * H), exit=g.get(a + 49 * H))

def fetch(overlap, outdir, one=False):
    os.makedirs(outdir, exist_ok=True)
    for v in VENUES:
        names = overlap.get(v, [])
        if one: names = names[:1]
        for n in names:
            for sat in (SATURDAYS[-1:] if one else SATURDAYS):
                if n.get("launch", "?") != "?" and n["launch"] >= sat and not one: continue      # not listed yet: no cell
                p = f"{outdir}/{v}__{n['symbol'].replace(':', '_').replace('/', '_')}__{sat}.json"
                if os.path.exists(p) and not one: continue
                a, b = window(sat)
                try: rows = FETCH[v](n["symbol"], a, b); err = None
                except urllib.error.HTTPError as e: rows, err = [], f"HTTP {e.code}"
                except Exception as e: rows, err = [], repr(e)[:120]
                c = cell(rows, a); c.update(venue=v, symbol=n["symbol"], base=n["base"], sat=sat, sat_usd=c.pop("sat"), err=err)
                if one: print(v, n["symbol"], sat, "| bars", c["bars"], "| sat_usd", round(c["sat_usd"]), "| entry", c["entry"], "| exit", c["exit"], "| err", err)
                else: json.dump(c, open(p, "w"))
                time.sleep(0.12)
        print("done", v, len(names), flush=True)

def words(cells):
    """PLAN P8 (cclxxiii). cells: dicts of ONE venue. Per (base, weekend) the venue's contracts of that base are summed."""
    agg = {}
    for c in cells:
        k = (c["base"], c["sat"]); a = agg.setdefault(k, dict(bars=0, sat=0.0, entry=0.0, exit=0.0, err=0, n=0))
        a["n"] += 1; a["bars"] += c["bars"]; a["sat"] += c["sat_usd"] or 0.0; a["entry"] += c["entry"] or 0.0; a["exit"] += c["exit"] or 0.0
        a["err"] += 1 if c.get("err") else 0
    served = {k: a for k, a in agg.items() if a["bars"] > 0}
    if not agg: return dict(word="NOT LISTED BEFORE F6", cells=0)
    out = dict(cells=len(agg), served=len(served), errors=sum(a["err"] for a in agg.values()))
    if len(served) < 0.5 * len(agg): out["word"] = "HISTORY NOT SERVED"; return out
    out["sat_share"] = sum(a["sat"] > 0 for a in served.values()) / len(served)
    carry = lambda a: a["entry"] / SHARE >= ORDER and a["exit"] / SHARE >= ORDER
    per_wk = {s: sum(carry(a) for (b, w), a in served.items() if w == s) for s in SATURDAYS}
    out["carrying_by_weekend"] = per_wk
    out["rule_weekends"] = sum(n >= MIN_CELLS for n in per_wk.values())
    out["median_entry_hour"] = st.median(a["entry"] for a in served.values())
    out["median_entry_5m_share"] = out["median_entry_hour"] / SHARE
    out["bases_carrying_half_their_weekends"] = sorted(b for b in {k[0] for k in served}
        if sum(carry(a) for (bb, w), a in served.items() if bb == b) >= 0.5 * sum(1 for (bb, w) in served if bb == b))
    if out["sat_share"] < 0.9: out["word"] = "NO WEEKEND MARKET"
    elif out["rule_weekends"] >= MIN_WEEKENDS: out["word"] = "GOES ON"
    else: out["word"] = "SHORT OR THIN"
    out["_agg"] = {f"{b}|{w}": a["entry"] for (b, w), a in served.items()}
    return out

def table(outdir):
    cells = [json.load(open(f"{outdir}/{f}")) for f in sorted(os.listdir(outdir)) if f.endswith(".json") and "__" in f]
    res = {v: words([c for c in cells if c["venue"] == v]) for v in VENUES}
    bn = res["binance"].get("_agg", {})
    for v in VENUES:
        r = res[v]; mine = r.pop("_agg", {})
        common = [k for k in mine if k in bn and bn[k] > 0]
        r["entry_dollars_over_binance_same_cells"] = (sum(mine[k] for k in common) / sum(bn[k] for k in common)) if common else None
        r["common_cells"] = len(common)
        print(f"\n== {v}: {r.get('word')}")
        for k, x in r.items():
            if k != "word": print("   ", k, "=", (round(x, 3) if isinstance(x, float) else x))
    json.dump(res, open(f"{outdir}/el_venue_count.json", "w"), indent=1)

def selftest():
    a, _ = window("2026-09-12"); H = 3_600_000
    rows = [(a + i * H, 1000.0) for i in range(50)]; c = cell(rows, a)
    assert c["bars"] == 50 and c["sat"] == 24_000 and c["entry"] == 1000 and c["exit"] == 1000
    mk = lambda base, sat, e, x, s=5.0, bars=50: dict(venue="v", symbol=base, base=base, sat=sat, bars=bars, sat_usd=s, entry=e, exit=x, err=None)
    big = [mk(f"N{i}", s, 200_000, 200_000) for i in range(12) for s in SATURDAYS]
    assert words(big)["word"] == "GOES ON" and words(big)["rule_weekends"] == 14
    thin = [mk(f"N{i}", s, 200_000, 50_000) for i in range(12) for s in SATURDAYS]          # the exit hour short of the order
    assert words(thin)["word"] == "SHORT OR THIN" and words(thin)["rule_weekends"] == 0
    nine = [mk(f"N{i}", s, 200_000, 200_000) for i in range(9) for s in SATURDAYS]           # nine names: under R109's n >= 10
    assert words(nine)["word"] == "SHORT OR THIN"
    shut = [mk(f"N{i}", s, 200_000, 200_000, s=0.0) for i in range(12) for s in SATURDAYS]   # nothing traded on Saturday
    assert words(shut)["word"] == "NO WEEKEND MARKET"
    none = [mk(f"N{i}", s, None, None, s=0.0, bars=0) for i in range(12) for s in SATURDAYS]
    assert words(none)["word"] == "HISTORY NOT SERVED" and words([])["word"] == "NOT LISTED BEFORE F6"
    try: window("2026-09-13"); raise SystemExit("the F6 assert did not fire")
    except AssertionError: pass
    print("selftest ok")

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "selftest": selftest()
    elif m in ("one", "run"): fetch(json.load(open(sys.argv[2])), sys.argv[3], one=(m == "one"))
    elif m == "table": table(sys.argv[2])
    else: print(__doc__ or "usage: one | run | table | selftest"); sys.exit(2)
