"""R134 (docs/PLAN.md §8, REGISTERED 2027-01-02 04:44 UTC on Vadim's "pm go") - the FETCH, the standard library alone, on the work VM.

Three things, each as the registration's Data line names it and nothing beside:
  (a) `listing`  the BTC hourly series paged again: per market before 2026-09-15 its condition id, the hour its slug names, and the
                 venue's own resolution (`outcomes`, `outcomePrices`). A market of F6's days: NOTHING is written.
  (b) `trades`   each market's public trade list (`/v2/trades?condition=...&taker_only=true&limit=1000`, by cursor to its end - the
                 route serves a market whole). WRITTEN TO DISK: only the rows stamped inside the two registered windows of the
                 market's own hour, five fields (stamp, side, outcome index, price, size - `slim_trade()` is the ONLY reader of a
                 trade row), and per market the pages, the row count, the count stamped at or after the cut, the first and last
                 stamp, whether the last page closed the list. No wallet, name or hash is indexed or written.
  (c) `klines`   Binance SPOT BTCUSDT 1-second candles: the monthly files 2025-05 ... 2026-08 and the DAILY files 2026-09-01 ...
                 09-14, each checked against the archive's own sha256. The monthly 2026-09 file is not fetched.

The windows (the registration's Marks line): M1 = the hour's start + 1,800 s, M2 = + 2,700 s, L = 15 s; window k = the stamps in
[Mk + 15, Mk + 75).

    python3 -I r134_pm_fetch.py selftest
    python3 -I r134_pm_fetch.py probe   <audit_dir> <outdir>     # three markets paged whole: HTTP, KEY NAMES, types, counts, clocks - no price
    python3 -I r134_pm_fetch.py listing <audit_dir> <outdir>     # -> <outdir>/r134_resolution.jsonl
    python3 -I r134_pm_fetch.py trades  <audit_dir> <outdir> [workers]   # -> <outdir>/r134_trades.jsonl (resumes; one line a market)
    python3 -I r134_pm_fetch.py klines  <outdir>                 # -> <outdir>/klines/*.zip

<audit_dir> holds the audit's `ew_pm_markets_BTC.jsonl` (output/ew/ew_pm_markets.tgz, unpacked).
"""
import json, sys, os, time, threading, hashlib, urllib.request, urllib.error, urllib.parse, datetime as dt, concurrent.futures as cf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ew_pm_audit as A                                                    # noqa: E402  (get's headers, the slug's hour, the cut)

F6_S = int(A.F6.timestamp())                                               # 2026-09-15 00:00 UTC
MARKS, LAG, WIN = (1800, 2700), 15, 60
MAX_PAGES = 600
KL = "https://data.binance.vision/data/spot"
MONTHS = [f"{y}-{m:02d}" for y, m in [(2025, k) for k in range(5, 13)] + [(2026, k) for k in range(1, 9)]]
DAYS = [f"2026-09-{d:02d}" for d in range(1, 15)]


def windows(h_end):
    hs = int(h_end) - 3600
    return [(hs + m + LAG, hs + m + LAG + WIN) for m in MARKS]


def slim_trade(r):
    """The ONLY reader of a trade row: (stamp s, side, outcome index, price, size). None if the row carries no stamp."""
    t = r.get("timestamp")
    if t is None: return None
    t = float(t); t = int(t / 1000.0 if t > 1e11 else t)
    try: oi = int(r.get("outcome_index"))
    except Exception: oi = -1
    try: p, s = float(r.get("price")), float(r.get("size"))
    except Exception: p, s = None, None
    return (t, str(r.get("side") or "").upper(), oi, p, s)


def keep(slims, h_end):
    """(the rows inside the two windows, the count stamped at or after the cut). A row at or after the cut is never kept."""
    w = windows(h_end)
    kept = [list(x) for x in slims if x[0] < F6_S and any(a <= x[0] < b for a, b in w)]
    return kept, sum(1 for x in slims if x[0] >= F6_S)


def get2(url, tries=7):
    """(status, json or None, error text): `A.get`'s answer with a longer wait on a rate limit or a server error."""
    code, obj, err = 0, None, ""
    for k in range(tries):
        code, obj, err = A.get(url)
        if code == 200 or code in (400, 404, 410): break
        time.sleep(min(60, 2 ** (k + 1)))
    return code, obj, err


def market_trades(cond, h_end, note=None):
    """One market's trade list paged to its end; only the windows' rows are kept."""
    cur, pages, n, n_cut, kept, fail, closed, tmin, tmax = None, 0, 0, 0, [], None, False, None, None
    t0 = time.time()
    while pages < MAX_PAGES:
        url = f"{A.DATA}/v2/trades?condition={cond}&taker_only=true&limit=1000" + (f"&cursor={urllib.parse.quote(str(cur))}" if cur else "")
        code, obj, err = get2(url)
        if code != 200: fail = [code, err[:120]]; break
        pages += 1
        sl = [x for x in (slim_trade(r) for r in A.unwrap(obj) if isinstance(r, dict)) if x is not None]
        if note: note(pages, obj, sl)
        k, c = keep(sl, h_end); kept += k; n_cut += c; n += len(sl)
        if sl:
            lo, hi = min(x[0] for x in sl), max(x[0] for x in sl)
            tmin, tmax = (lo if tmin is None else min(tmin, lo)), (hi if tmax is None else max(tmax, hi))
        cur = A.next_cursor(obj)
        if not cur or not sl: closed = True; break
    kept.sort(key=lambda x: x[0])
    return dict(cond=cond, h_end=int(h_end), pages=pages, rows=n, n_cut=n_cut, closed=closed, fail=fail, t_min=tmin, t_max=tmax, kept=kept, secs=round(time.time() - t0, 1))


def cells(audit_dir):
    """The audit's BTC markets before the cut whose slug names an hour - every one of them (the one-market-an-hour rule is the read's)."""
    rows = [r for r in A.before(A.rows_of(audit_dir, "BTC")) if r.get("h_end") and r.get("cond")]
    for r in rows: assert A.iso(r["h_end"]) < A.F6, "a market of F6's days among the cells"
    return sorted(rows, key=lambda r: (r["h_end"], str(r["event_id"])))


def probe(audit_dir, outdir):
    rows = cells(audit_dir); print("cells:", len(rows), "| first", rows[0]["h_end"], "| last", rows[-1]["h_end"])
    for i in (len(rows) // 50, len(rows) // 2, len(rows) - 200):
        r = rows[i]; end = A.iso(r["h_end"]).timestamp(); print("\n", r["slug"], "| hour end", r["h_end"], "| vol", r["vol"], flush=True)

        def note(pg, obj, sl, end=end):
            raw = A.unwrap(obj)
            if pg == 1:
                print("  ", A.shape(obj))
                if raw: print("   types:", {k: type(raw[0].get(k)).__name__ for k in ("timestamp", "side", "outcome_index", "price", "size", "outcome")})
            if sl: print(f"   page {pg}: rows {len(sl)} | first/last row's stamp from the hour's end, s: {sl[0][0] - end:.0f} / {sl[-1][0] - end:.0f}", flush=True)

        m = market_trades(r["cond"], end, note)
        sides, ois = {}, {}
        for x in m["kept"]: sides[x[1]] = sides.get(x[1], 0) + 1; ois[x[2]] = ois.get(x[2], 0) + 1
        w = windows(end)
        print("   pages", m["pages"], "| rows", m["rows"], "| closed", m["closed"], "| fail", m["fail"], "| at or after the cut", m["n_cut"], "| secs", m["secs"],
              "| first/last stamp from the hour's end:", (m["t_min"] - end if m["t_min"] else None), (m["t_max"] - end if m["t_max"] else None))
        print("   kept in the two windows:", [sum(1 for x in m["kept"] if a <= x[0] < b) for a, b in w], "| by side", sides, "| by outcome index", ois)


def listing(audit_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    want = {r["cond"] for r in cells(audit_dir)}
    ser = A.series(); print("hourly series:", ser.get("BTC"), flush=True)
    n = npage = skipped = 0; fails = []
    with open(os.path.join(outdir, "r134_resolution.jsonl"), "w") as f:
        for sid, _, _ in ser.get("BTC", []):
            cur = None
            while True:
                code, obj, err = A.page(sid, cur)
                if code != 200: fails.append((sid, npage, code, err)); break
                npage += 1
                for ev in A.unwrap(obj):
                    for m in (ev.get("markets") or []):
                        e = A.iso(m.get("endDate") or ev.get("endDate")); h = A.hour_end(ev.get("slug") or m.get("slug"), e)
                        if e is None or e >= A.F6 or h is None or h >= A.F6 or m.get("conditionId") not in want: skipped += 1; continue   # F6's days and the unlisted: nothing read
                        row = dict(event_id=ev.get("id"), cond=m.get("conditionId"), h_end=h.isoformat(), closed=m.get("closed"))
                        for k in ("outcomes", "outcomePrices"):
                            v = m.get(k)
                            try: v = json.loads(v) if isinstance(v, str) else v
                            except Exception: v = None
                            row[k] = v
                        f.write(json.dumps(row) + "\n"); n += 1
                cur = obj.get("next_cursor") if isinstance(obj, dict) else None
                if not cur: break
                time.sleep(0.08)
    print("pages", npage, "| rows written", n, "| of", len(want), "cells | skipped (later or unlisted)", skipped, "| failed pages", fails, flush=True)
    json.dump(dict(pages=npage, rows=n, cells=len(want), skipped=skipped, fails=fails), open(os.path.join(outdir, "r134_resolution_log.json"), "w"))


def done_of(path):
    """The markets already paged to their end without a failure (the last line a market wins)."""
    last = {}
    if os.path.exists(path):
        for line in open(path):
            try: r = json.loads(line)
            except Exception: continue
            last[r["cond"]] = bool(r.get("closed") and not r.get("fail"))
    return {c for c, ok in last.items() if ok}


def trades(audit_dir, outdir, workers=6):
    os.makedirs(outdir, exist_ok=True); path = os.path.join(outdir, "r134_trades.jsonl")
    rows = cells(audit_dir); done = done_of(path); todo = [r for r in rows if r["cond"] not in done]
    print("cells", len(rows), "| done", len(done), "| to page", len(todo), "| workers", workers, flush=True)
    lock, t0, k, pages, bad = threading.Lock(), time.time(), 0, 0, 0
    with open(path, "a") as f, cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(market_trades, r["cond"], A.iso(r["h_end"]).timestamp()) for r in todo]
        for fu in cf.as_completed(futs):
            m = fu.result()
            with lock:
                f.write(json.dumps(m) + "\n"); f.flush()
                k += 1; pages += m["pages"]; bad += int(bool(m["fail"]) or not m["closed"])
                if k % 100 == 0 or k == len(todo):
                    el = time.time() - t0
                    print(f"{k} / {len(todo)} markets | pages {pages} | not closed or failed {bad} | {el:.0f} s | {pages / max(el, 1):.1f} pages a s | left about {(len(todo) - k) * el / k / 60:.0f} min", flush=True)
    print("done: markets paged to their end", len(done_of(path)), "of", len(rows), flush=True)


def klines(outdir):
    d = os.path.join(outdir, "klines"); os.makedirs(d, exist_ok=True); bad = []
    names = [("monthly", f"BTCUSDT-1s-{m}.zip") for m in MONTHS] + [("daily", f"BTCUSDT-1s-{x}.zip") for x in DAYS]
    for kind, name in names:
        p, url = os.path.join(d, name), f"{KL}/{kind}/klines/BTCUSDT/1s/{name}"
        try:
            want = urllib.request.urlopen(url + ".CHECKSUM", timeout=60).read().decode().split()[0]
            if not (os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == want):
                urllib.request.urlretrieve(url, p + ".part"); os.replace(p + ".part", p)
            ok = hashlib.sha256(open(p, "rb").read()).hexdigest() == want
        except Exception as e:
            ok = False; print(name, "FAILED", repr(e)[:160], flush=True)
        if not ok: bad.append(name)
        print(name, os.path.getsize(p) if os.path.exists(p) else None, "sha256 ok" if ok else "NOT OK", flush=True)
    print("files", len(names), "| not ok", bad, flush=True)
    json.dump(dict(files=[n for _, n in names], not_ok=bad), open(os.path.join(outdir, "r134_klines_log.json"), "w"))


def selftest():
    end = dt.datetime(2026, 3, 1, 12, tzinfo=A.UTC).timestamp(); hs = int(end) - 3600
    assert windows(end) == [(hs + 1815, hs + 1875), (hs + 2715, hs + 2775)]
    raw = [{"timestamp": hs + 1814, "side": "BUY", "outcome_index": 0, "price": 0.5, "size": 100, "proxy_wallet": "0xw", "name": "n", "transaction_hash": "0xh"},
           {"timestamp": hs + 1815, "side": "buy", "outcome_index": "1", "price": "0.41", "size": "7.5", "proxy_wallet": "0xw"},
           {"timestamp": (hs + 2774) * 1000, "side": "SELL", "outcome_index": 0, "price": 0.9, "size": 3},
           {"timestamp": hs + 2775, "side": "BUY", "outcome_index": 0, "price": 0.9, "size": 3},
           {"timestamp": F6_S, "side": "BUY", "outcome_index": 0, "price": 0.9, "size": 3}, {"side": "BUY"}]
    sl = [x for x in (slim_trade(r) for r in raw) if x is not None]
    assert len(sl) == 5 and all(len(x) == 5 for x in sl) and "0xw" not in json.dumps(sl) and "0xh" not in json.dumps(sl)
    k, c = keep(sl, end)
    assert k == [[hs + 1815, "BUY", 1, 0.41, 7.5], [hs + 2774, "SELL", 0, 0.9, 3.0]] and c == 1, (k, c)
    late = F6_S + 3600                                                    # a window that would lie past the cut keeps nothing
    assert keep([(late - 3600 + 1820, "BUY", 0, 0.5, 1.0)], late) == ([], 1)
    assert slim_trade({"timestamp": 5, "outcome_index": None, "price": None, "size": "x"}) == (5, "", -1, None, None)
    assert MONTHS[0] == "2025-05" and MONTHS[-1] == "2026-08" and len(MONTHS) == 16 and DAYS[0] == "2026-09-01" and DAYS[-1] == "2026-09-14" and "2026-09" not in MONTHS
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jsonl")
        open(p, "w").write(json.dumps(dict(cond="a", closed=True, fail=None)) + "\n" + json.dumps(dict(cond="b", closed=False, fail=None)) + "\n" +
                           json.dumps(dict(cond="c", closed=True, fail=[429, ""])) + "\n" + json.dumps(dict(cond="c", closed=True, fail=None)) + "\nbroken\n")
        assert done_of(p) == {"a", "c"}
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["selftest"]: selftest()
    elif a[:1] == ["probe"] and len(a) == 3: probe(a[1], a[2])
    elif a[:1] == ["listing"] and len(a) == 3: listing(a[1], a[2])
    elif a[:1] == ["trades"] and len(a) in (3, 4): trades(a[1], a[2], int(a[3]) if len(a) == 4 else 6)
    elif a[:1] == ["klines"] and len(a) == 2: klines(a[1])
    else: print(__doc__); sys.exit(2)
