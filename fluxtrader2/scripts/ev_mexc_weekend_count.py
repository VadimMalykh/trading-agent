"""Decision EU's last line ("mexc"; PLAN P8 (cccxii)), taken up on Vadim's "let's continue" of 2027-01-01 as a LABEL-FREE COUNT:
did MEXC's US stock perpetuals TRADE over the weekends of 2025-08-16 ... 2026-05-09, and how many dollars?
No registration, no gate on a return, no fold spent, no ledger row. DOLLARS AND CLOCKS ONLY.

Why: every weekend read here so far (R109, R123, R126, R133) is one of the same 18 of 2026-05-16 ... 09-12, and R124's 14 are F6's.
MEXC listed US stock perpetuals from 2025-07-23 - weekends EARLIER than anything read on any venue. If a weekend market existed
there, a gross-only read of R109's rule on those weekends would be the first look at the fade in a different PERIOD (not a
different book of the same weekends). If MEXC's contracts did not trade on Saturdays, or trade next to nothing, there is no
weekend price to fade and the line closes here.

    python3 -I ev_mexc_weekend_count.py selftest
    python3 -I ev_mexc_weekend_count.py plan  <mexc_contracts.json>            # names x Saturdays from the saved list; no request
    python3 -I ev_mexc_weekend_count.py one   <mexc_contracts.json> <outdir>   # one name x two weekends: the page's shape
    python3 -I ev_mexc_weekend_count.py run   <mexc_contracts.json> <outdir>   # the fetch (resumable: a cell on disk is not asked again)
    python3 -I ev_mexc_weekend_count.py table <mexc_contracts.json> <outdir>   # the word and the rows

Run where MEXC resolves (the serve host, a folder of its own outside the serving roots; standard library only).

LABEL-FREE: of every hourly bar only its opening time (`time`) and its turnover in USDT (`amount`) are taken out of the answer;
the answer's price arrays are never indexed (see `bars`). No move, no premium, no return is computed anywhere in this file.
Nothing at or after 2026-09-15 00:00 UTC is asked for (asserted in `clocks`).

Seen before this text: the saved contract list of 2026-12-25 (`venue_lists_20261225/mexc_contracts.json`: symbols, creation
and opening times, fee flags, today's index sources); EL's table row for MEXC on the 14 summer weekends of 2026 (median entry
hour 41,000 USDT, 0.08 of this exchange's, 1 weekend of 14 carrying the 10,000 order on ten names). NOT seen: any MEXC bar of
2025, any MEXC price of any date, its rule page for closed hours.

Fixed here BEFORE it runs (committed first):
  names       the list's contracts tagged `mc-trade-zone-usstocks`, quoted in USDT. A name is a cell of a Saturday if its
              `createTime` is at least 14 days before that Saturday 00:00 UTC (EU's "listed a fortnight before"). The list is
              TODAY's (2026-12-25): a contract delisted before that day is not in it - said, not mended.
  Saturdays   every Saturday 2025-08-16 ... 2026-05-09 (39). PART E = 2025-08-16 ... 2026-02-07 (26): before this exchange
              listed a stock perpetual - weekends no read of any venue touched. PART D = 2026-02-14 ... 05-09 (13): this
              exchange's fixed-mode months, already described by R109 and R126 (+37.1 / +37.0 gross). HOLIDAY-JOINED weekends
              (2025-08-30 Labor Day, 2026-01-17 King's day, 2026-02-14 Presidents' Day, 2026-04-04 Good Friday) are fetched and
              printed and do NOT count toward the word: PLAIN part E = 24 Saturdays.
  clocks      R = the Sunday's 20:00 New York (the tz database; the overnight session's start, R109's "outside price returns")
              = Monday 00:00 UTC in summer time, 01:00 UTC in winter. The window = the 1h bars opening in [Saturday 00:00 UTC,
              R + 2 h). Entry hour = the bar opening at R - 2 h (R109's entry); exit hour = the bar opening at R + 1 h (its exit).
  a cell      bars served in the window; Saturday's dollars and how many of Saturday's 24 hours traded (amount > 0); the entry
              hour's and the exit hour's dollars; the dollars of every hour by its offset from R (for the profile row).
  A PRICE     a cell CARRIES A PRICE if its entry hour and its exit hour each traded at least 12,000 USDT - a twelfth of it
              (one 5m bar's share) is 1,000 USDT, a tenth of R109's order: the hour's close is a traded price. It is NOT
              capacity (EL's row already says MEXC is thin) - the question here is a gross history line, not a book.
  THE WORD    on PLAIN part E alone:
              HISTORY NOT SERVED   fewer than half of the planned cells return a bar;
              NO WEEKEND MARKET    of the served cells fewer than 90 % traded at all on Saturday, OR the median served cell
                                   traded in fewer than 12 of Saturday's 24 hours;
              GOES ON              at least 18 of the 24 plain Saturdays have 10 or more cells carrying a price (R109's n >= 10);
              SHORT OR THIN        otherwise.
              Only GOES ON licenses the next step: MEXC's closed-hours rule read from its own page (2025's text, an archive
              copy), then a registration DRAFTED for Vadim's word. Any other word closes the line (PLAN section 7).
  rows        described beside the word, no rule on them: part D and the holiday-joined weekends; the same count at R109's own
              order (120,000 USDT an hour); by calendar month the cells, the carrying cells, the median entry hour; the hourly
              profile (share of a weekend's dollars by offset from R, pooled); the names by how many weekends they carry.
The marks (12,000; 18 of 24; 90 %; 12 hours; the fortnight) are mine, written before any MEXC bar of these dates was asked for.
Never: this count re-run with another mark, part or clock; a price array of these answers indexed by anything.
"""
import json, os, sys, time, urllib.request, urllib.error, datetime as dt, statistics as st
from zoneinfo import ZoneInfo

UA = {"User-Agent": "Mozilla/5.0"}
UTC = dt.timezone.utc
NY = ZoneInfo("America/New_York")
F6 = dt.datetime(2026, 9, 15, tzinfo=UTC)
FIRST, LAST = dt.date(2025, 8, 16), dt.date(2026, 5, 9)
PART_E_LAST = dt.date(2026, 2, 7)
HOLIDAY_JOINED = {"2025-08-30", "2026-01-17", "2026-02-14", "2026-04-04"}
TAG = "mc-trade-zone-usstocks"
FORTNIGHT_MS = 14 * 86_400_000
H = 3_600_000
PRICE_HOUR = 12_000.0       # a cell carries a price: entry and exit hour each >= this
ORDER_HOUR = 120_000.0      # R109's own order: 10,000 x 12 (described row)
MIN_CELLS = 10              # R109's n >= 10
MIN_WEEKENDS = 18           # of the 24 plain Saturdays of part E
MIN_SAT_SHARE = 0.9
MIN_SAT_HOURS = 12

def saturdays():
    out, d = [], FIRST
    while d <= LAST: out.append(d.isoformat()); d += dt.timedelta(days=7)
    return out

def part(sat): return "E" if dt.date.fromisoformat(sat) <= PART_E_LAST else "D"

def clocks(sat):
    """(window start, R, window end) in ms. R = the Sunday's 20:00 New York."""
    d = dt.date.fromisoformat(sat); assert d.weekday() == 5, sat
    a = dt.datetime(d.year, d.month, d.day, tzinfo=UTC)
    sun = d + dt.timedelta(days=1)
    r = dt.datetime(sun.year, sun.month, sun.day, 20, 0, tzinfo=NY).astimezone(UTC)
    b = r + dt.timedelta(hours=2)
    assert b <= F6, "a bar of F6 would be asked for"
    return int(a.timestamp() * 1000), int(r.timestamp() * 1000), int(b.timestamp() * 1000)

def names(lst):
    out = []
    for c in lst["data"]:
        if TAG in (c.get("conceptPlate") or []) and c.get("quoteCoin") == "USDT":
            out.append(dict(symbol=c["symbol"], created=int(c["createTime"]), opening=int(c.get("openingTime") or 0),
                            zero_fee=bool(c.get("isZeroFeeRate"))))
    return sorted(out, key=lambda n: (n["created"], n["symbol"]))

def plan(lst):
    """[(symbol, saturday)] - a name is a cell of a Saturday if created >= 14 days before its 00:00 UTC."""
    out = []
    for sat in saturdays():
        a, _, _ = clocks(sat)
        out += [(n["symbol"], sat) for n in names(lst) if n["created"] <= a - FORTNIGHT_MS]
    return out

def bars(answer):
    """The ONLY reader of an answer: [(open_ms, usdt)] from its `time` and `amount` arrays. No price array is indexed."""
    d = (answer or {}).get("data") or {}
    return [(int(t) * 1000, float(x)) for t, x in zip(d.get("time") or [], d.get("amount") or [])]

def get(url, t=30):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=t) as r: return json.loads(r.read())

def ask(sym, a, b):
    return bars(get(f"https://contract.mexc.com/api/v1/contract/kline/{sym}?interval=Min60&start={a // 1000}&end={b // 1000 - 1}"))

def cell(rows, a, r, b):
    g = {t: v for t, v in rows if a <= t < b}
    sat = [v for t, v in g.items() if t < a + 24 * H]
    return dict(bars=len(g), sat_usd=sum(sat), sat_hours=sum(v > 0 for v in sat), entry=g.get(r - 2 * H), exit=g.get(r + H),
                by_offset={str((t - r) // H): v for t, v in sorted(g.items())})

def fetch(lst, outdir, one=False):
    os.makedirs(outdir, exist_ok=True)
    todo = plan(lst)
    if one: todo = [todo[0], [c for c in todo if c[0] == todo[0][0]][-1]]
    for i, (sym, sat) in enumerate(todo):
        p = f"{outdir}/mexc__{sym}__{sat}.json"
        if os.path.exists(p) and not one: continue
        a, r, b = clocks(sat); err = None; rows = []
        for attempt in range(3):
            try: rows = ask(sym, a, b); err = None; break
            except urllib.error.HTTPError as e: err = f"HTTP {e.code}"
            except Exception as e: err = repr(e)[:120]
            time.sleep(2 + 3 * attempt)
        c = cell(rows, a, r, b); c.update(symbol=sym, sat=sat, err=err)
        if one:
            print(sym, sat, "| bars", c["bars"], "| sat_usd", round(c["sat_usd"]), "| sat_hours", c["sat_hours"], "| entry", c["entry"],
                  "| exit", c["exit"], "| first/last offset", (min(map(int, c["by_offset"])) if c["by_offset"] else None),
                  (max(map(int, c["by_offset"])) if c["by_offset"] else None), "| err", err)
        else: json.dump(c, open(p, "w"))
        if not one and i % 200 == 0: print("cell", i, "of", len(todo), flush=True)
        time.sleep(0.15)
    print("done", len(todo), flush=True)

def carries(c, mark): return (c["entry"] or 0.0) >= mark and (c["exit"] or 0.0) >= mark

def word(cells, sats):
    """cells: the fetched cells of the Saturdays `sats` (planned ones, served or not)."""
    out = dict(saturdays=len(sats), cells=len(cells))
    if not cells: out["word"] = "HISTORY NOT SERVED"; return out
    served = [c for c in cells if c["bars"] > 0]
    out["served"] = len(served); out["errors"] = sum(1 for c in cells if c.get("err"))
    if len(served) < 0.5 * len(cells): out["word"] = "HISTORY NOT SERVED"; return out
    out["sat_share"] = sum(c["sat_usd"] > 0 for c in served) / len(served)
    out["median_sat_hours"] = st.median(c["sat_hours"] for c in served)
    per = {s: sum(carries(c, PRICE_HOUR) for c in served if c["sat"] == s) for s in sats}
    per_order = {s: sum(carries(c, ORDER_HOUR) for c in served if c["sat"] == s) for s in sats}
    out["carrying_a_price_by_weekend"] = per
    out["weekends_with_10_carrying_a_price"] = sum(n >= MIN_CELLS for n in per.values())
    out["carrying_the_order_by_weekend"] = per_order
    out["weekends_with_10_carrying_the_order"] = sum(n >= MIN_CELLS for n in per_order.values())
    out["median_entry_hour"] = st.median((c["entry"] or 0.0) for c in served)
    out["median_exit_hour"] = st.median((c["exit"] or 0.0) for c in served)
    out["median_sat_usd"] = st.median(c["sat_usd"] for c in served)
    if out["sat_share"] < MIN_SAT_SHARE or out["median_sat_hours"] < MIN_SAT_HOURS: out["word"] = "NO WEEKEND MARKET"
    elif out["weekends_with_10_carrying_a_price"] >= MIN_WEEKENDS: out["word"] = "GOES ON"
    else: out["word"] = "SHORT OR THIN"
    return out

def profile(cells):
    """Pooled share of the weekends' dollars by hour offset from R (a cell's dollars over its own total, averaged)."""
    acc, n = {}, 0
    for c in cells:
        tot = sum(c["by_offset"].values())
        if tot <= 0: continue
        n += 1
        for k, v in c["by_offset"].items(): acc[int(k)] = acc.get(int(k), 0.0) + v / tot
    return {k: round(100 * v / n, 2) for k, v in sorted(acc.items())} if n else {}

def table(lst, outdir):
    pl = plan(lst)
    cells = []
    for sym, sat in pl:
        p = f"{outdir}/mexc__{sym}__{sat}.json"
        assert os.path.exists(p), f"not fetched: {sym} {sat}"
        cells.append(json.load(open(p)))
    sats = saturdays()
    plain_e = [s for s in sats if part(s) == "E" and s not in HOLIDAY_JOINED]
    plain_d = [s for s in sats if part(s) == "D" and s not in HOLIDAY_JOINED]
    hol = [s for s in sats if s in HOLIDAY_JOINED]
    assert len(sats) == 39 and len(plain_e) == 24 and len(plain_d) == 11 and len(hol) == 4
    pick = lambda ss: [c for c in cells if c["sat"] in ss]
    res = dict(THE_WORD_plain_part_E=word(pick(plain_e), plain_e), described_plain_part_D=word(pick(plain_d), plain_d),
               described_holiday_joined=word(pick(hol), hol))
    months = {}
    for c in cells:
        m = months.setdefault(c["sat"][:7], dict(cells=0, served=0, carrying_a_price=0, carrying_the_order=0, entry=[]))
        m["cells"] += 1; m["served"] += c["bars"] > 0; m["carrying_a_price"] += carries(c, PRICE_HOUR)
        m["carrying_the_order"] += carries(c, ORDER_HOUR); m["entry"].append(c["entry"] or 0.0)
    res["by_month"] = {k: dict(cells=m["cells"], served=m["served"], carrying_a_price=m["carrying_a_price"],
                               carrying_the_order=m["carrying_the_order"], median_entry_hour=round(st.median(m["entry"])))
                       for k, m in sorted(months.items())}
    res["profile_pct_by_offset_plain_E"] = profile(pick(plain_e))
    res["profile_pct_by_offset_plain_D"] = profile(pick(plain_d))
    by_name = {}
    for c in pick(plain_e):
        b = by_name.setdefault(c["symbol"], [0, 0]); b[0] += 1; b[1] += carries(c, PRICE_HOUR)
    res["names_plain_E_cells_and_carrying"] = dict(sorted(by_name.items(), key=lambda kv: -kv[1][1]))
    res["zero_fee_today"] = {n["symbol"]: n["zero_fee"] for n in names(lst) if n["symbol"] in by_name}
    json.dump(res, open(f"{outdir}/ev_mexc_weekend_count.json", "w"), indent=1)
    for k, r in res.items():
        print(f"\n== {k}" + (f": {r.get('word')}" if isinstance(r, dict) and "word" in r else ""))
        if isinstance(r, dict):
            for kk, x in r.items():
                if kk != "word": print("   ", kk, "=", (round(x, 3) if isinstance(x, float) else x))

def selftest():
    s = saturdays(); assert len(s) == 39 and s[0] == "2025-08-16" and s[-1] == "2026-05-09"
    assert sum(part(x) == "E" for x in s) == 26 and HOLIDAY_JOINED <= set(s)
    ms = lambda *a: int(dt.datetime(*a, tzinfo=UTC).timestamp() * 1000)
    assert clocks("2025-08-16") == (ms(2025, 8, 16), ms(2025, 8, 18, 0), ms(2025, 8, 18, 2))      # summer: R = Monday 00:00 UTC
    assert clocks("2025-11-01")[1] == ms(2025, 11, 3, 1)                                          # the clocks went back that Sunday
    assert clocks("2026-01-10")[1] == ms(2026, 1, 12, 1) and clocks("2026-03-07")[1] == ms(2026, 3, 9, 0)
    assert clocks("2026-09-12")[2] == ms(2026, 9, 14, 2)                                          # the last weekend wholly before F6
    try: clocks("2026-09-19"); raise SystemExit("the F6 assert did not fire")
    except AssertionError: pass
    a, r, b = clocks("2025-08-16")
    ans = dict(data=dict(time=[(a + i * H) // 1000 for i in range(50)], amount=[1000.0] * 50, close=["never read"] * 50))
    c = cell(bars(ans), a, r, b)
    assert c["bars"] == 50 and c["sat_usd"] == 24_000 and c["sat_hours"] == 24 and c["entry"] == 1000 and c["exit"] == 1000
    assert c["by_offset"]["-48"] == 1000 and c["by_offset"]["1"] == 1000 and "2" not in c["by_offset"]
    lst = dict(data=[dict(symbol=f"N{i}STOCK_USDT", quoteCoin="USDT", conceptPlate=[TAG], createTime=ms(2025, 7, 25), openingTime=0,
                          isZeroFeeRate=True) for i in range(12)] +
                    [dict(symbol="LATESTOCK_USDT", quoteCoin="USDT", conceptPlate=[TAG], createTime=ms(2025, 8, 3), openingTime=0),
                     dict(symbol="COIN_USDT", quoteCoin="USDT", conceptPlate=["mc-trade-zone-other"], createTime=ms(2025, 1, 1))])
    pl = plan(lst)
    assert ("LATESTOCK_USDT", "2025-08-16") not in pl and ("LATESTOCK_USDT", "2025-08-23") in pl and not any(x[0] == "COIN_USDT" for x in pl)
    plain_e = [x for x in s if part(x) == "E" and x not in HOLIDAY_JOINED]; assert len(plain_e) == 24
    mk = lambda sym, sat, e, x, su=5.0, sh=24, n=50: dict(symbol=sym, sat=sat, bars=n, sat_usd=su, sat_hours=sh, entry=e, exit=x, by_offset={}, err=None)
    good = [mk(f"N{i}", x, 20_000, 20_000) for i in range(12) for x in plain_e]
    w = word(good, plain_e); assert w["word"] == "GOES ON" and w["weekends_with_10_carrying_a_price"] == 24 and w["weekends_with_10_carrying_the_order"] == 0
    thin = [mk(f"N{i}", x, 20_000, 5_000) for i in range(12) for x in plain_e]; assert word(thin, plain_e)["word"] == "SHORT OR THIN"
    few = [mk(f"N{i}", x, 20_000, 20_000) for i in range(12) for x in plain_e[:17]]; assert word(few, plain_e)["word"] == "SHORT OR THIN"
    nine = [mk(f"N{i}", x, 20_000, 20_000) for i in range(9) for x in plain_e]; assert word(nine, plain_e)["word"] == "SHORT OR THIN"
    shut = [mk(f"N{i}", x, 20_000, 20_000, su=0.0, sh=0) for i in range(12) for x in plain_e]; assert word(shut, plain_e)["word"] == "NO WEEKEND MARKET"
    stray = [mk(f"N{i}", x, 20_000, 20_000, sh=5) for i in range(12) for x in plain_e]; assert word(stray, plain_e)["word"] == "NO WEEKEND MARKET"
    none = [mk(f"N{i}", x, None, None, su=0.0, sh=0, n=0) for i in range(12) for x in plain_e]; assert word(none, plain_e)["word"] == "HISTORY NOT SERVED"
    assert word([], plain_e)["word"] == "HISTORY NOT SERVED"
    assert profile([dict(by_offset={"-2": 1.0, "1": 3.0})]) == {-2: 25.0, 1: 75.0}
    print("selftest ok")

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "selftest": selftest()
    elif m == "plan":
        lst = json.load(open(sys.argv[2])); pl = plan(lst); ns = names(lst)
        print("names tagged", len(ns), "| cells", len(pl), "| Saturdays", len(saturdays()))
        for s in saturdays(): print(s, part(s), "holiday-joined" if s in HOLIDAY_JOINED else "plain", sum(1 for x in pl if x[1] == s))
    elif m in ("one", "run"): fetch(json.load(open(sys.argv[2])), sys.argv[3], one=(m == "one"))
    elif m == "table": table(json.load(open(sys.argv[2])), sys.argv[3])
    else: print(__doc__); sys.exit(2)
