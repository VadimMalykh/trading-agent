"""Decision EV (PLAN P8; Vadim's "brainstorm too", 2027-01-01): the FUNDING GAP between the SAME US stock perpetual on this exchange
and on Hyperliquid `xyz` - a DESCRIBED count in (cccxiii)'s kind, with a kill rule. No registration, no gate on a return, no fold
spent, no ledger row.

The question: a position SHORT a stock perpetual on one venue and LONG the same stock's perpetual on the other carries (nearly) no
price risk; what it earns is the difference of the two venues' funding. AH2 closed the cross-venue carry on COINS ("not a product",
2026-10-18) and (cccxiii) the same-wallet USDT / USDC twin (+2.25 % a year, DEAD at a 4 % rule). The stock perpetuals were never
counted: a young product, two different crowds, and - if the weekend book goes to a second venue in January - capital that sits on
both venues 165 hours of the week's 168. Is the gap big and persistent enough to be worth a registration?

What it reads: each venue's own funding history of the 27 names of `ft2/hl_xyz_names_20261228.csv`, settlement TIME and RATE only
(this exchange: /fapi/v1/fundingRate - its `markPrice` field is never indexed; Hyperliquid: `fundingHistory` - its `premium` field is
never indexed), settlements BEFORE 2026-09-15 00:00 UTC only (asserted). No price, bar, premium, volume or book.

Seen before this text: a probe of row TIMES only (`scripts/ev_probe.py hlfund`: Hyperliquid serves xyz:NVDA's hourly funding from
2025-11-12, TSLA 2025-11-13, MSTR 2025-12-02). NOT seen: any funding rate of a stock perpetual on Hyperliquid; this exchange's
stock-perpetual funding as a series (it entered R109's / R124's net per position only).

Fixed here BEFORE it runs (committed first):
  pair        a name of the list: Hyperliquid's coin `xyz:<BASE>` and this exchange's `<BASE>USDT`. A name either venue does not
              serve is printed and dropped.
  day         a UTC day's funding on a venue = the sum of that day's settlements (hourly there; 4 h or 8 h here). A day counts
              for a pair when both venues have at least one settlement on it.
  gap         g = funding(this exchange) - funding(Hyperliquid), a day; +g is what a SHORT here hedged by a LONG there receives.
              Annualised x 365, in % of one leg's notional.
  month       a calendar month with at least 20 common days (2026-09 has 14: it is no month).
  rows        per pair: days, each venue's mean, the gap's mean, the share of months above zero; the gap on Saturdays + Sundays
              against Monday ... Friday (described: the weekend's funding is the closure's, R109's net already holds it).
  the trade   "follow": each month the side is the sign of the PREVIOUS month's mean gap (known when the month begins), held the
              month; its gap that month, pooled over pair-months, gross - for a previous |gap| of at least 0, 5 and 10 % a year.
  THE WORD    NOT DEAD only if the "follow" row at |previous gap| >= 5 % a year earns at least 8 % a year gross, on at least 40
              pair-months, with at least 60 % of them positive; otherwise DEAD, recorded and closed.
              (8 %: two venues are two margins - the money sits twice, so 8 % of a leg is about 4 % of the capital at one times a
              venue, AA5's kind of number; four taker legs a turn are not in the row and are said beside it.)
              Only NOT DEAD licenses the next step: a registration DRAFTED for Vadim's word (with OKX's archive files as a third
              venue, each venue's margin rule read, the legs' costs). Marks of mine: 5 %, 8 %, 40, 60 %, the 20 days.
Never: this count re-run with another mark, side rule or window; a field other than time and rate indexed.

  python3 -I ev_stock_funding_gap.py run <names.csv> <outdir>     (a host that reaches both venues - the serve host; stdlib only)
  python3 -I ev_stock_funding_gap.py selftest
"""
import csv, json, os, sys, time, urllib.request, statistics as st, datetime as dt
from collections import defaultdict

UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
UTC = dt.timezone.utc
F6_MS = int(dt.datetime(2026, 9, 15, tzinfo=UTC).timestamp() * 1000)
START_MS = int(dt.datetime(2025, 9, 1, tzinfo=UTC).timestamp() * 1000)
MIN_PREV = (0.0, 5.0, 10.0)
WORD_PREV, WORD_EARN, WORD_CELLS, WORD_POS = 5.0, 8.0, 40, 0.60

def get(url, data=None, t=30, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA, data=(json.dumps(data).encode() if data is not None else None))
            with urllib.request.urlopen(req, timeout=t) as r: return json.loads(r.read())
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 + 3 * k)

def keep(rows):
    """[(ms, rate)] strictly before F6 - asserted, sorted, one row a settlement time."""
    out = sorted({int(ms): float(r) for ms, r in rows}.items())
    assert all(ms < F6_MS for ms, _ in out), "a settlement of F6 was kept"
    return out

def f_here(sym):
    rows, a = [], START_MS
    while True:
        try: d = get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={a}&endTime={F6_MS - 1}&limit=1000")
        except Exception as e: return None, repr(e)[:100]
        if not d: break
        rows += [(x["fundingTime"], x["fundingRate"]) for x in d]          # time and rate only
        if len(d) < 1000: break
        a = int(d[-1]["fundingTime"]) + 1; time.sleep(0.2)
    return keep(rows), None

def f_there(coin):
    rows, a = [], START_MS
    while True:
        try: d = get("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": coin, "startTime": a, "endTime": F6_MS - 1})
        except Exception as e: return None, repr(e)[:100]
        if not d: break
        rows += [(x["time"], x["fundingRate"]) for x in d]                 # time and rate only
        if len(d) < 500: break
        a = int(d[-1]["time"]) + 1; time.sleep(0.25)
    return keep(rows), None

def daily(rows):
    d, n = defaultdict(float), defaultdict(int)
    for ms, rate in rows:
        k = dt.datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d"); d[k] += rate; n[k] += 1
    return dict(d), dict(n)

def ann(x): return 100.0 * 365.0 * x

def pair_rows(a, b):
    """a = this exchange's daily funding, b = Hyperliquid's; the gap by month, weekend against weekdays."""
    days = sorted(set(a) & set(b))
    if not days: return dict(days=0, month_gap={})
    g = {d: a[d] - b[d] for d in days}
    bym = defaultdict(list)
    for d in days: bym[d[:7]].append(g[d])
    mm = {m: st.fmean(v) for m, v in bym.items() if len(v) >= 20}
    wk = [g[d] for d in days if dt.date.fromisoformat(d).weekday() >= 5]; wd = [g[d] for d in days if dt.date.fromisoformat(d).weekday() < 5]
    return dict(days=len(days), first=days[0], last=days[-1],
                here_pct_yr=round(ann(st.fmean(a[d] for d in days)), 2), there_pct_yr=round(ann(st.fmean(b[d] for d in days)), 2),
                gap_pct_yr=round(ann(st.fmean(g.values())), 2), months=len(mm),
                share_months_pos=round(sum(v > 0 for v in mm.values()) / len(mm), 2) if mm else None,
                gap_weekend_pct_yr=round(ann(st.fmean(wk)), 2) if wk else None, gap_weekday_pct_yr=round(ann(st.fmean(wd)), 2) if wd else None,
                month_gap={m: mm[m] for m in sorted(mm)})

def follow(pairs):
    cells = []
    for sym, r in pairs.items():
        mg = r["month_gap"]; ms = sorted(mg)
        for p, m in zip(ms, ms[1:]):
            y, mo = int(p[:4]), int(p[5:]); nxt = f"{y + (mo == 12)}-{(mo % 12) + 1:02d}"
            if m != nxt or mg[p] == 0: continue                               # only consecutive months
            cells.append((sym, m, ann(abs(mg[p])), ann(mg[m]) * (1 if mg[p] > 0 else -1)))
    out = {}
    for lo in MIN_PREV:
        v = [c[3] for c in cells if c[2] >= lo]
        bm = defaultdict(list)
        for c in cells:
            if c[2] >= lo: bm[c[1]].append(c[3])
        out[f"prev>={lo:g}"] = dict(pair_months=len(v), pairs=len({c[0] for c in cells if c[2] >= lo}),
                                    mean_pct_yr=round(st.fmean(v), 2) if v else None, median_pct_yr=round(st.median(v), 2) if v else None,
                                    share_pos=round(sum(x > 0 for x in v) / len(v), 2) if v else None,
                                    by_month={m: [len(x), round(st.fmean(x), 2)] for m, x in sorted(bm.items())})
    return out

def word(f):
    a = f[f"prev>={WORD_PREV:g}"]
    ok = a["pair_months"] >= WORD_CELLS and (a["mean_pct_yr"] or 0) >= WORD_EARN and (a["share_pos"] or 0) >= WORD_POS
    return "NOT DEAD" if ok else "DEAD"

def selftest():
    days = [f"2026-{m:02d}-{d:02d}" for m in range(2, 9) for d in range(1, 29)]
    hi = {d: 0.0004 for d in days}; lo = {d: 0.0001 for d in days}
    r = pair_rows(hi, lo)
    assert r["days"] == len(days) and abs(r["gap_pct_yr"] - 10.95) < 1e-9 and r["months"] == 7 and r["share_months_pos"] == 1.0, r
    seven = {f"N{i}": (r if i % 2 else pair_rows(lo, hi)) for i in range(7)}
    f = follow(seven)
    assert f["prev>=5"]["pair_months"] == 42 and abs(f["prev>=5"]["mean_pct_yr"] - 10.95) < 1e-9 and f["prev>=5"]["share_pos"] == 1.0, f
    assert word(f) == "NOT DEAD"
    assert word(follow({k: seven[k] for k in list(seven)[:6]})) == "DEAD"                    # 36 pair-months: under the forty
    small = pair_rows({d: 0.00025 for d in days}, {d: 0.0001 for d in days})                  # 5.5 % a year: over the 5, under the 8
    assert word(follow({f"N{i}": small for i in range(7)})) == "DEAD"
    flip = {d: (0.0004 if int(d[5:7]) % 2 else 0.0001) for d in days}                         # the gap changes side every month
    assert follow({f"N{i}": pair_rows(flip, {d: 0.00025 for d in days}) for i in range(7)})["prev>=5"]["share_pos"] == 0.0
    d, n = daily([(1769904000000, 0.0001), (1769918400000, 0.0002), (1769990400000, 0.0001)])
    assert abs(d["2026-02-01"] - 0.0003) < 1e-12 and n["2026-02-01"] == 2 and d["2026-02-02"] == 0.0001
    try: keep([(F6_MS, 0.0)]); raise SystemExit("the F6 assert did not fire")
    except AssertionError: pass
    assert pair_rows({"2026-09-01": 0.1}, {"2026-08-01": 0.1})["days"] == 0
    print("selftest PASS")

def run(names_csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    names = [r for r in csv.DictReader(open(names_csv))]
    pairs, dropped, meta = {}, {}, {}
    for r in names:
        coin, sym = r["coin"], r["base"] + "USDT"
        h, eh = f_here(sym); t, et = f_there(coin)
        if not h or not t: dropped[r["base"]] = dict(here=(len(h) if h else eh), there=(len(t) if t else et)); continue
        a, na = daily(h); b, nb = daily(t)
        pr = pair_rows(a, b)
        meta[r["base"]] = dict(here_rows=len(h), there_rows=len(t), here_per_day=st.median(na.values()), there_per_day=st.median(nb.values()))
        if pr["days"] == 0: dropped[r["base"]] = dict(here=len(h), there=len(t), common_days=0); continue
        pairs[r["base"]] = pr
        print(r["base"], {k: v for k, v in pr.items() if k != "month_gap"}, flush=True)
        time.sleep(0.2)
    f = follow(pairs)
    res = dict(word=word(f), follow=f, pairs=pairs, dropped=dropped, meta=meta,
               median_abs_gap_pct_yr=round(st.median(abs(p["gap_pct_yr"]) for p in pairs.values()), 2) if pairs else None,
               median_here_pct_yr=round(st.median(p["here_pct_yr"] for p in pairs.values()), 2) if pairs else None,
               median_there_pct_yr=round(st.median(p["there_pct_yr"] for p in pairs.values()), 2) if pairs else None)
    json.dump(res, open(f"{outdir}/ev_stock_funding_gap.json", "w"), indent=1)
    print("\ndropped:", dropped)
    print("median |gap| % a year:", res["median_abs_gap_pct_yr"], "| median funding here / there:", res["median_here_pct_yr"], "/", res["median_there_pct_yr"])
    for k, v in f.items(): print("follow", k, v)
    print("\nTHE WORD:", res["word"])

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "selftest": selftest()
    elif m == "run": run(sys.argv[2], sys.argv[3])
    else: print(__doc__); sys.exit(2)
