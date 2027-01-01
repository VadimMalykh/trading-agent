"""Decision EV's optional word "pm" (Vadim, 2027-01-01 23:23 UTC): a LABEL-FREE AUDIT of a prediction market's hourly crypto
"Up or Down" markets (Polymarket) - is there a history big enough, deep enough, cheap enough and fine enough to be worth a registration?
No registration. NO PRICE AND NO OUTCOME IS PARSED: of a listing only ids, slugs, clocks, the traded volume, the fee fields, the rule
text and the token / condition ids are taken (`slim()` is the only reader of a listing row; `outcomePrices`, `outcomes`,
`lastTradePrice`, `bestBid`, `bestAsk` and every other field are never indexed and never written to disk); of a price history and of
a trade list only each row's TIME (`times()` is the only reader). Nothing of a market that ended at or after 2026-09-15 00:00 UTC
(F6's days) is read but its end clock and its fee fields - those markets are COUNTED by month as "later" and kept for April.

THE RULE, fixed here and committed BEFORE any such listing is paged (marks from README's HANDOFF 2027-01-01 22:12 UTC, unchanged):
the word is spoken on BTC's hourly series; ETH, SOL, XRP are described beside it. DEAD if ANY of
  N  fewer than 5,000 closed hourly BTC markets ended before 2026-09-15;
  V  their median traded volume under 10,000 USD a market;
  F  a taker fee over 1 % of the notional a side at a price of 0.50 - by the venue's published schedule (docs read 2027-01-02 by a
     sub-agent: fee = C x rate x p x (1 - p), "Crypto - all other markets" rate 0.01 -> 0.5 %) AND by the markets' own fee fields,
     the larger of the readings deciding;
  G  no served history finer than five minutes: of 60 BTC markets sampled evenly by end clock over the months before 2026-09-15,
     fewer than 48 have, inside their own hour [end - 3600 s, end), at least 13 served points with a median gap under 300 s - from
     ONE source, the price-history endpoint (60 s buckets asked) OR the public trade list (times only); which source, said.
NOT DEAD only if all four pass; NOT COUNTED if a listing could not be paged (said, with the HTTP answer) - never a guess.
NOT DEAD is NOT a finding about money: it licenses a registration DRAFT for Vadim's word, nothing else.

CORRECTION after the one-page probe (2027-01-01 23:30 UTC, commit 2c088c3 ran it), made BEFORE the bulk paging, no mark changed:
(1) a listing page over 50 rows is served gzip only (the HTTP 406 of yesterday) - the header added; (2) a market's `endDate` is NOT
the end of its hour (the first market: endDate 12:00 UTC, its title's candle 1 AM ET = 05:00 - 06:00 UTC) and no field carries the
hour - so "their own hour" in G is the candle NAMED IN THE SLUG ("...-may-28-1-am-et-candle", New York time -> UTC, `hour_end()`),
the window [h_end - 3600 s, h_end); a market is "later" if its endDate OR its candle's end is at or after 2026-09-15; G's sample is
drawn from the markets whose slug parses, the share that parses printed (under 95 % = NOT COUNTED); (3) the older price-history
route answers HTTP 410 (retired) - only the documented one is asked.

    python3 -I ew_pm_audit.py selftest
    python3 -I ew_pm_audit.py probe <outdir>      # HTTP answers and KEY NAMES only, one page each - before the bulk paging
    python3 -I ew_pm_audit.py count <outdir>      # page the four hourly series, slim rows to <outdir>/ew_pm_markets_<ASSET>.jsonl
    python3 -I ew_pm_audit.py grain <outdir>      # the 60 sampled BTC markets: times of served points and of trades
    python3 -I ew_pm_audit.py table <outdir>      # the marks, the word -> <outdir>/ew_pm_audit.json
"""
import json, sys, os, re, time, gzip, zoneinfo, urllib.request, urllib.parse, urllib.error, datetime as dt, statistics as st, hashlib

GAMMA, DATA, CLOB = "https://gamma-api.polymarket.com", "https://data-api.polymarket.com", "https://clob.polymarket.com"
UA = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Accept-Encoding": "gzip"}   # large listing pages are served compressed only (HTTP 406 otherwise)
UTC = dt.timezone.utc
F6 = dt.datetime(2026, 9, 15, tzinfo=UTC)
MIN_MARKETS, MIN_MEDIAN_USD, MAX_FEE_EVEN, MAX_GAP_S, MIN_POINTS, SAMPLE, MIN_SAMPLE_OK = 5000, 10000.0, 0.01, 300, 13, 60, 48
DOCS_RATE = 0.01                                            # the published schedule, "Crypto - all other markets" (read 2027-01-02)
ASSETS = {"BTC": ("bitcoin", "btc"), "ETH": ("ethereum", "eth"), "SOL": ("solana", "sol"), "XRP": ("xrp", "ripple")}
FEE_KEYS = ("feesEnabled", "feeSchedule", "feeType", "makerBaseFee", "takerBaseFee")
NEVER = ("outcomePrices", "outcomes", "lastTradePrice", "bestBid", "bestAsk", "price", "p", "oneDayPriceChange", "umaResolutionStatus")
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"

def get(url, t=40):
    """(status, parsed json or None, short error text). Never raises on an HTTP answer."""
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=t) as r:
                raw = r.read(); raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
                return r.status, json.loads(raw), ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and k < 2: time.sleep(3 + 5 * k); continue
            return e.code, None, (e.read()[:160].decode("utf-8", "replace") if e.fp else "")
        except Exception as e:
            if k < 2: time.sleep(3 + 5 * k); continue
            return 0, None, repr(e)[:160]

def iso(s):
    if not s: return None
    try:
        d = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=UTC)
    except Exception: return None

def unwrap(obj, names=("events", "data", "items", "results", "history", "trades")):
    """The list inside an answer, whatever it is wrapped in."""
    if isinstance(obj, list): return obj
    if isinstance(obj, dict):
        for n in names:
            if isinstance(obj.get(n), list): return obj[n]
    return []

def template(text):
    """A rule text with its dates and numbers blanked, so that one template counts once."""
    s = re.sub(r"\d+", "#", (text or "").lower()); s = re.sub(MONTHS, "MON", s)
    return re.sub(r"\s+", " ", s).strip()

NY = zoneinfo.ZoneInfo("America/New_York")
SLUG_H = re.compile(r"-(" + MONTHS + r")-(\d{1,2})(?:-(\d{4}))?-(\d{1,2})-?(am|pm)-et")

def hour_end(slug, end):
    """The end (UTC) of the one-hour candle a slug names, the year taken from the market's end clock. None if the slug does not parse."""
    g = SLUG_H.search(slug or "")
    if not g or end is None: return None
    mon, day, h, ap = MONTHS.split("|").index(g.group(1)) + 1, int(g.group(2)), int(g.group(4)) % 12, g.group(5)
    best = None
    for y in ((int(g.group(3)),) if g.group(3) else (end.year - 1, end.year, end.year + 1)):
        try: t = dt.datetime(y, mon, day, h + (12 if ap == "pm" else 0), tzinfo=NY).astimezone(UTC) + dt.timedelta(hours=1)
        except ValueError: continue
        if best is None or abs((t - end).total_seconds()) < abs((best - end).total_seconds()): best = t
    return best if best is not None and abs((best - end).total_seconds()) <= 14 * 86400 else None

def slim(ev, m):
    """The ONLY reader of a listing row. A market that ended at or after F6: its end clock and fee fields, nothing else."""
    e = iso(m.get("endDate") or ev.get("endDate"))
    h = hour_end(ev.get("slug") or m.get("slug"), e)
    row = dict(event_id=ev.get("id"), end=e.isoformat() if e else None, later=bool(e and (e >= F6 or (h is not None and h >= F6))))
    row["fee"] = {k: m.get(k) for k in FEE_KEYS if k in m}
    if e is None or row["later"]: return row
    s0 = iso(m.get("eventStartTime") or ev.get("startTime") or m.get("startDate"))
    vol = m.get("volumeNum"); vol = m.get("volume") if vol is None else vol; vol = ev.get("volume") if vol is None else vol
    try: vol = float(vol)
    except Exception: vol = None
    tok = m.get("clobTokenIds")
    try: tok = json.loads(tok) if isinstance(tok, str) else tok
    except Exception: tok = None
    tp = template(m.get("description") or ev.get("description"))
    row.update(slug=ev.get("slug"), h_end=h.isoformat() if h else None, start=s0.isoformat() if s0 else None, vol=vol, cond=m.get("conditionId"), tokens=tok,
               res=m.get("resolutionSource") or ev.get("resolutionSource") or "", tpl=hashlib.md5(tp.encode()).hexdigest()[:10], _tpl=tp)
    return row

def times(obj):
    """The ONLY reader of a price history or a trade list: each row's time, epoch seconds. No other field is indexed."""
    out = []
    for r in unwrap(obj):
        if not isinstance(r, dict): continue
        for k in ("t", "timestamp", "ts", "time", "bucket_start", "bucketStart", "start"):
            if k in r:
                v = r[k]
                if isinstance(v, str) and not v.isdigit():
                    d = iso(v); v = d.timestamp() if d else None
                if v is not None:
                    v = float(v); out.append(v / 1000.0 if v > 1e11 else v)
                break
    return sorted(out)

def gap_ok(ts, end):
    """Points inside [end - 3600, end): (n, median gap, ok)."""
    w = [t for t in ts if end - 3600 <= t < end]
    if len(w) < 2: return len(w), None, False
    g = st.median(b - a for a, b in zip(w, w[1:]))
    return len(w), g, (len(w) >= MIN_POINTS and g < MAX_GAP_S)

def fee_even(rate, exponent=None):
    """The taker fee as a share of the notional at p = 0.50: the published formula C x rate x p x (1 - p) over C x p; when a market's
    own schedule carries an exponent other than 1, also the reading C x p x rate x (p (1 - p))^exponent - the LARGER is returned."""
    a = float(rate) * 0.5
    if exponent in (None, 1, 1.0): return a
    return max(a, float(rate) * 0.25 ** float(exponent))

def sample_idx(n, k=SAMPLE):
    return sorted({i * n // k for i in range(k)}) if n >= k else list(range(n))

def asset_of(s):
    t = " " + re.sub(r"[^a-z0-9]+", " ", ((s.get("title") or "") + " " + (s.get("slug") or "")).lower()) + " "
    if "up or down" not in t: return None
    for a, keys in ASSETS.items():
        if any(" " + k + " " in t for k in keys): return a
    return None

def series():
    """The hourly 'Up or Down' series of the four assets: {asset: [(id, slug, created)]}."""
    out = {}
    for off in range(0, 3000, 100):
        code, rows, err = get(f"{GAMMA}/series?limit=100&offset={off}")
        if code != 200: print("series page", off, "HTTP", code, err); break
        if not rows: break
        for s in rows:
            if str(s.get("recurrence") or "").lower() != "hourly": continue
            a = asset_of(s)
            if a: out.setdefault(a, []).append((s.get("id"), s.get("slug"), s.get("createdAt")))
        time.sleep(0.1)
    return out

def page(sid, cursor=None, extra=None):
    q = {"series_id": sid, "closed": "true", "limit": 100}
    if cursor: q["after_cursor"] = cursor
    if extra: q.update(extra)
    return get(f"{GAMMA}/events/keyset?" + urllib.parse.urlencode(q))

def hist(token, end):
    """Served price points of one token inside its hour: [(source, http, times)] - the documented route, then the older one."""
    a, b = int(end) - 3600, int(end)
    out = []
    for name, url in (("v2", f"{DATA}/v2/prices-history?token_id={token}&start={a}&end={b}&bucket_seconds=60"),):
        code, obj, err = get(url); out.append((name, code, times(obj) if code == 200 else [], err or shape(obj))); time.sleep(0.1)
    return out

def shape(obj):
    """KEY NAMES of an answer and of its first row - for the probe and the log; no value."""
    rows = unwrap(obj); top = sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__
    pg = obj.get("pagination") if isinstance(obj, dict) else None
    return (f"top {top} | pagination keys {sorted(pg.keys()) if isinstance(pg, dict) else None} | rows {len(rows)} | "
            f"row keys {sorted(rows[0].keys()) if rows and isinstance(rows[0], dict) else None}")

def next_cursor(obj):
    """The cursor of the next page, wherever the answer carries it; None at the last page."""
    if not isinstance(obj, dict): return None
    for box in (obj.get("pagination"), obj):
        if isinstance(box, dict):
            if box.get("has_more") is False or box.get("hasMore") is False: return None
            for k in ("next_cursor", "nextCursor", "cursor", "next"):
                if box.get(k): return box[k]
    return None

def trades(cond, end, pages=6):
    """Times of the public trades of one market inside its hour, up to `pages` pages of 1,000 by the answer's cursor."""
    a, b = int(end) - 3600, int(end); ts, cur, code, err, sh = [], None, 0, "", ""
    for _ in range(pages):
        code, obj, err = get(f"{DATA}/v2/trades?condition={cond}&start={a}&end={b}&limit=1000" + (f"&cursor={urllib.parse.quote(str(cur))}" if cur else ""))
        if code != 200: break
        sh = sh or shape(obj); got = times(obj); ts += got
        cur = next_cursor(obj)
        if not cur or not got: break
        time.sleep(0.1)
    return "v2", code, sorted(ts), err or sh

def probe(outdir):
    ser = series(); print("hourly series:", ser)
    if "BTC" not in ser: print("no BTC hourly series matched - NOT COUNTED"); return
    sid = ser["BTC"][0][0]
    code, obj, err = page(sid, extra={"end_date_max": "2026-09-14T00:00:00Z"})
    print("keyset HTTP", code, err, "| top keys:", sorted(obj.keys()) if isinstance(obj, dict) else type(obj).__name__)
    evs = unwrap(obj)
    print("events on the page:", len(evs), "| next_cursor present:", bool(isinstance(obj, dict) and obj.get("next_cursor")))
    if not evs: return
    ev = evs[0]; ms = ev.get("markets") or []
    print("event keys:", sorted(ev.keys())); print("markets in the event:", len(ms))
    if not ms: return
    print("market keys:", sorted(ms[0].keys()))
    r = slim(ev, ms[0]); tpl = r.pop("_tpl", "")
    print("slim row:", {k: (v if k != "tokens" else [str(x)[:12] + "..." for x in (v or [])]) for k, v in r.items()})
    print("rule text, dates and numbers blanked:", tpl[:900])
    if r.get("later") or not r.get("h_end"): print("the page's first market is not before F6 or its slug does not parse - nothing more asked"); return
    for ev2 in (evs[0], evs[len(evs) // 2], evs[-1]):                      # three markets of the page: times only
        r = slim(ev2, (ev2.get("markets") or [{}])[0]); r.pop("_tpl", None)
        if r.get("later") or not r.get("h_end"): print("skipped", r.get("slug")); continue
        end = iso(r["h_end"]).timestamp(); off = lambda ts: (round(min(ts) - end), round(max(ts) - end)) if ts else None
        print("\n", r["slug"], "| endDate", r["end"], "| hour end", r["h_end"], "| vol", r["vol"])
        for name, code, ts, err in hist((r.get("tokens") or [None])[0], end):
            print("  history", name, "HTTP", code, err, "| points", len(ts), "| first/last s from the hour's end", off(ts), "| in the hour:", gap_ok(ts, end))
        name, code, ts, err = trades(r.get("cond"), end)
        print("  trades", name, "HTTP", code, err, "| rows", len(ts), "| first/last s from the hour's end", off(ts), "| in the hour:", gap_ok(ts, end))

def count(outdir):
    os.makedirs(outdir, exist_ok=True); ser = series(); print("hourly series:", ser, flush=True)
    json.dump(ser, open(os.path.join(outdir, "ew_pm_series.json"), "w"))
    tpls = {}
    for a, lst in sorted(ser.items()):
        n = npage = 0; fails = []
        with open(os.path.join(outdir, f"ew_pm_markets_{a}.jsonl"), "w") as f:
            for sid, slug, _ in lst:
                cur = None
                while True:
                    code, obj, err = page(sid, cur)
                    if code != 200: fails.append((sid, npage, code, err)); break
                    npage += 1
                    for ev in unwrap(obj):
                        for m in (ev.get("markets") or []):
                            r = slim(ev, m); r["series"] = sid
                            tp = r.pop("_tpl", None)
                            if tp is not None: tpls.setdefault(r["tpl"], tp)
                            f.write(json.dumps(r) + "\n"); n += 1
                    cur = obj.get("next_cursor") if isinstance(obj, dict) else None
                    if not cur: break
                    time.sleep(0.08)
        print(a, "| pages", npage, "| market rows", n, "| failed pages", fails, flush=True)
        json.dump(fails, open(os.path.join(outdir, f"ew_pm_fails_{a}.json"), "w"))
    json.dump(tpls, open(os.path.join(outdir, "ew_pm_templates.json"), "w"))

def rows_of(outdir, a):
    p = os.path.join(outdir, f"ew_pm_markets_{a}.jsonl")
    if not os.path.exists(p): return []
    seen, out = set(), []
    for line in open(p):
        r = json.loads(line); k = (r.get("event_id"), r.get("cond"), r.get("end"))
        if k in seen: continue
        seen.add(k); out.append(r)
    return out

def before(rows):
    out = [r for r in rows if r.get("end") and not r.get("later")]
    for r in out: assert iso(r["end"]) < F6 and (not r.get("h_end") or iso(r["h_end"]) < F6), "a market of F6's days among the counted"
    return sorted(out, key=lambda r: r["end"])

def grain(outdir):
    rows = sorted((r for r in before(rows_of(outdir, "BTC")) if r.get("h_end")), key=lambda r: r["h_end"]); idx = sample_idx(len(rows)); out = []
    for i in idx:
        r = rows[i]; end = iso(r["h_end"]).timestamp(); assert iso(r["end"]) < F6 and iso(r["h_end"]) < F6
        rec = dict(h_end=r["h_end"], end=r["end"], event_id=r["event_id"], vol=r.get("vol"))
        tok = (r.get("tokens") or [None])[0]
        for name, code, ts, err in (hist(tok, end) if tok else []):
            n, g, ok = gap_ok(ts, end); rec["hist_" + name] = dict(http=code, served=len(ts), n=n, gap=g, ok=ok, err=err)
        if r.get("cond"):
            name, code, ts, err = trades(r["cond"], end); n, g, ok = gap_ok(ts, end)
            w = [t for t in ts if end - 3600 <= t < end]
            rec["trades"] = dict(src=name, http=code, served=len(ts), n=n, gap=g, ok=ok, err=err, last10=sum(1 for t in w if t >= end - 600))
        out.append(rec); print(rec, flush=True); time.sleep(0.15)
    json.dump(out, open(os.path.join(outdir, "ew_pm_grain.json"), "w"), indent=1)

def q(v, p): return v[min(len(v) - 1, int(p * len(v)))] if v else None

def table(outdir):
    res = dict(rule=dict(MIN_MARKETS=MIN_MARKETS, MIN_MEDIAN_USD=MIN_MEDIAN_USD, MAX_FEE_EVEN=MAX_FEE_EVEN, MAX_GAP_S=MAX_GAP_S,
                         MIN_POINTS=MIN_POINTS, SAMPLE=SAMPLE, MIN_SAMPLE_OK=MIN_SAMPLE_OK), assets={})
    tpls = json.load(open(os.path.join(outdir, "ew_pm_templates.json"))) if os.path.exists(os.path.join(outdir, "ew_pm_templates.json")) else {}
    for a in ASSETS:
        allr = rows_of(outdir, a); b = before(allr); later = [r for r in allr if r.get("later")]
        fp = os.path.join(outdir, f"ew_pm_fails_{a}.json"); fails = json.load(open(fp)) if os.path.exists(fp) else [["no count file"]]
        vols = sorted(r["vol"] for r in b if r.get("vol") is not None)
        bym, volm, latm, fees, lfees, tp, rs, durs = {}, {}, {}, {}, {}, {}, {}, []
        lag = sorted((iso(r["end"]) - iso(r["h_end"])).total_seconds() for r in b if r.get("h_end"))
        hours = {r["h_end"] for r in b if r.get("h_end")}
        for r in b:
            k = (r.get("h_end") or r["end"])[:7]; bym[k] = bym.get(k, 0) + 1
            if r.get("vol") is not None: volm.setdefault(k, []).append(r["vol"])
            fk = json.dumps(r.get("fee"), sort_keys=True); fees[fk] = fees.get(fk, 0) + 1
            tp[r.get("tpl")] = tp.get(r.get("tpl"), 0) + 1; rs[r.get("res")] = rs.get(r.get("res"), 0) + 1
            if r.get("start"): durs.append((iso(r["end"]) - iso(r["start"])).total_seconds())
        for r in later:
            k = (r.get("end") or "")[:7]; latm[k] = latm.get(k, 0) + 1
            fk = json.dumps(r.get("fee"), sort_keys=True); lfees[fk] = lfees.get(fk, 0) + 1
        rates = []
        for fk in list(fees) + list(lfees):
            fs = (json.loads(fk) or {}).get("feeSchedule")
            if isinstance(fs, dict) and fs.get("rate") is not None: rates.append(fee_even(fs["rate"], fs.get("exponent")))
        top = sorted(tp.items(), key=lambda kv: -kv[1])[:3]
        res["assets"][a] = dict(n_before=len(b), n_later=len(later), n_hour_parsed=len(lag), n_distinct_hours=len(hours),
                                end_minus_hour_end_s=dict(p10=q(lag, .1), median=q(lag, .5), p90=q(lag, .9), zero=sum(1 for x in lag if x == 0)), failed_pages=fails, first_end=b[0]["end"] if b else None, last_end=b[-1]["end"] if b else None,
                                vol_n=len(vols), vol_median=st.median(vols) if vols else None, vol_p10=q(vols, .1), vol_p25=q(vols, .25), vol_p75=q(vols, .75), vol_p90=q(vols, .9),
                                by_month=dict(sorted(bym.items())), vol_median_by_month={k: round(st.median(v)) for k, v in sorted(volm.items())},
                                later_by_month=dict(sorted(latm.items())), fee_fields_before=fees, fee_fields_later=lfees, fee_even_fields_max=max(rates) if rates else None,
                                hour_len_median_s=st.median(durs) if durs else None, hour_len_not_3600=sum(1 for d in durs if d != 3600),
                                resolution_source=rs, templates=[dict(n=n, text=tpls.get(h, "")[:1200]) for h, n in top], n_templates=len(tp))
    gp = os.path.join(outdir, "ew_pm_grain.json"); g = json.load(open(gp)) if os.path.exists(gp) else []
    src = {}
    for name in ("hist_v2", "trades"):
        got = [x[name] for x in g if name in x]
        src[name] = dict(asked=len(got), http_200=sum(1 for x in got if x["http"] == 200), ok=sum(1 for x in got if x["ok"]),
                         n_median=st.median(x["n"] for x in got) if got else None,
                         gap_median=(st.median(x["gap"] for x in got if x["gap"] is not None) if any(x["gap"] is not None for x in got) else None))
    tr = [x["trades"] for x in g if "trades" in x and x["trades"]["n"]]
    res["grain"] = dict(sampled=len(g), sources=src, trades_full_pages=sum(1 for x in tr if x["served"] >= 1000),
                        trades_last10_share=(sum(x["last10"] for x in tr) / sum(x["n"] for x in tr) if tr else None))
    B = res["assets"]["BTC"]; fee_docs = fee_even(DOCS_RATE); fee = max(fee_docs, B["fee_even_fields_max"] or 0.0)
    marks = dict(N=B["n_before"] >= MIN_MARKETS, V=(B["vol_median"] is not None and B["vol_median"] >= MIN_MEDIAN_USD), F=fee <= MAX_FEE_EVEN,
                 G=any(s["ok"] >= MIN_SAMPLE_OK for s in src.values()))
    counted = B["n_before"] > 0 and not B["failed_pages"] and len(g) >= min(SAMPLE, B["n_before"]) and B["n_hour_parsed"] >= 0.95 * B["n_before"]
    res["fee_even"] = dict(docs=fee_docs, fields_max=B["fee_even_fields_max"], deciding=fee)
    res["marks"] = marks; res["word"] = "NOT COUNTED" if not counted else ("NOT DEAD" if all(marks.values()) else "DEAD")
    json.dump(res, open(os.path.join(outdir, "ew_pm_audit.json"), "w"), indent=1)
    for a, v in res["assets"].items():
        print(f"\n{a}: before F6 {v['n_before']} ({v['first_end']} .. {v['last_end']}) | later {v['n_later']} | failed pages {v['failed_pages']}")
        print("   slug hour parsed:", v["n_hour_parsed"], "| distinct hours:", v["n_distinct_hours"], "| endDate - hour end, s:", v["end_minus_hour_end_s"])
        print("   volume USD a market: n", v["vol_n"], "median", v["vol_median"], "p10", v["vol_p10"], "p25", v["vol_p25"], "p75", v["vol_p75"], "p90", v["vol_p90"])
        print("   by month:", v["by_month"]); print("   median volume by month:", v["vol_median_by_month"]); print("   later by month (count only):", v["later_by_month"])
        print("   fee fields before:", v["fee_fields_before"]); print("   fee fields later:", v["fee_fields_later"])
        print("   hour length median s:", v["hour_len_median_s"], "| not 3600:", v["hour_len_not_3600"], "| resolutionSource:", v["resolution_source"], "| templates:", v["n_templates"])
        for t in v["templates"][:2]: print("   rule text x", t["n"], ":", t["text"][:900])
    print("\ngrain:", json.dumps(res["grain"], indent=1)); print("fee at 0.50:", res["fee_even"]); print("marks:", marks); print("WORD:", res["word"])

def selftest():
    assert slim({"id": 1}, {"endDate": "2026-09-15T00:00:00Z", "volumeNum": 5, "outcomePrices": "x", "conditionId": "c", "feesEnabled": True}) == \
        dict(event_id=1, end="2026-09-15T00:00:00+00:00", later=True, fee={"feesEnabled": True}), "a later market keeps its end clock and fee fields only"
    r = slim({"id": 2, "slug": "s", "volume": 7}, {"endDate": "2026-09-14T23:00:00Z", "eventStartTime": "2026-09-14T22:00:00Z", "volumeNum": "12.5",
              "outcomePrices": "[\"1\",\"0\"]", "outcomes": "[\"Up\",\"Down\"]", "lastTradePrice": 0.99, "bestBid": 0.98, "clobTokenIds": "[\"11\",\"22\"]",
              "conditionId": "0xc", "description": "Resolves Up if the close on May 27, 3PM is >= the open 1.", "feeSchedule": {"rate": 0.01, "exponent": 1}})
    assert hour_end("bitcoin-up-or-down-may-28-1-am-et-candle", dt.datetime(2025, 5, 28, 12, tzinfo=UTC)) == dt.datetime(2025, 5, 28, 6, tzinfo=UTC)
    assert hour_end("bitcoin-up-or-down-december-31-11pm-et", dt.datetime(2026, 1, 1, 5, tzinfo=UTC)) == dt.datetime(2026, 1, 1, 5, tzinfo=UTC)      # EST, the year from the end clock
    assert hour_end("bitcoin-up-or-down-january-1-12am-et", dt.datetime(2026, 1, 1, 6, tzinfo=UTC)) == dt.datetime(2026, 1, 1, 6, tzinfo=UTC)
    assert hour_end("bitcoin-up-or-down-july-4-2025-12-pm-et", dt.datetime(2025, 7, 4, 17, tzinfo=UTC)) == dt.datetime(2025, 7, 4, 17, tzinfo=UTC)
    assert hour_end("bitcoin-up-or-down-hourly", dt.datetime(2025, 7, 4, tzinfo=UTC)) is None and hour_end("x-may-28-1-am-et", None) is None
    assert slim({"id": 3, "slug": "bitcoin-up-or-down-september-14-8pm-et"}, {"endDate": "2026-09-14T23:59:00Z", "volumeNum": 9}) == \
        dict(event_id=3, end="2026-09-14T23:59:00+00:00", later=True, fee={}), "a candle that ends at or after F6 is later whatever the end clock"
    assert not r["later"] and r["vol"] == 12.5 and r["tokens"] == ["11", "22"] and r["cond"] == "0xc" and r["start"].startswith("2026-09-14T22")
    assert not any(k in r for k in NEVER) and "0.99" not in json.dumps(r) and "Up\\\"" not in json.dumps({k: v for k, v in r.items() if k != "_tpl"})
    assert r["_tpl"] == "resolves up if the close on MON #, #pm is >= the open #."
    assert template("A 1\n b  22 March") == "a # b # MON"
    assert times({"history": [{"t": 100, "p": 0.5}, {"t": 40, "p": 0.1}]}) == [40.0, 100.0] and times([{"timestamp": 1700000000000, "price": 1}]) == [1700000000.0]
    assert times([{"timestamp": "2026-01-01T00:00:00Z", "price": 0.3}]) == [dt.datetime(2026, 1, 1, tzinfo=UTC).timestamp()]
    end = 10000.0
    assert gap_ok([end - 3600 + 60 * i for i in range(60)], end) == (60, 60.0, True)
    assert gap_ok([end - 3600 + 300 * i for i in range(12)], end)[2] is False and gap_ok([end - 3600 + 300 * i for i in range(13)], end)[2] is False   # 300 s is not under 300
    assert gap_ok([end - 3600 + 299 * i for i in range(13)], end)[2] is True and gap_ok([end, end + 5], end) == (0, None, False)
    assert fee_even(0.01) == 0.005 and fee_even(0.05) == 0.025 and fee_even(0.25, 2) == max(0.125, 0.25 * 0.0625) and fee_even(0.07, 0.5) == 0.035
    assert sample_idx(6000) == [i * 100 for i in range(60)] and sample_idx(3) == [0, 1, 2] and len(sample_idx(61)) == 60
    assert asset_of({"title": "Bitcoin Up or Down - Hourly", "slug": "btc-up-or-down-hourly"}) == "BTC" and asset_of({"title": "XRP Up or Down Hourly"}) == "XRP"
    assert asset_of({"title": "Bitcoin above 100k"}) is None and asset_of({"title": "Ethereum Up or Down"}) == "ETH"
    assert next_cursor({"data": [], "pagination": {"next_cursor": "abc", "has_more": True}}) == "abc" and next_cursor({"pagination": {"next_cursor": "abc", "has_more": False}}) is None
    assert next_cursor({"next_cursor": "z"}) == "z" and next_cursor({"pagination": {}}) is None and next_cursor([1]) is None
    assert unwrap({"events": [1], "next_cursor": "x"}) == [1] and unwrap([2]) == [2] and unwrap({"a": 1}) == []
    try: before([dict(end="2026-09-14T00:00:00+00:00", h_end="2026-09-15T00:00:00+00:00", later=False)]); raise SystemExit("the F6 assert did not fire on a candle")
    except AssertionError: pass
    try: before([dict(end="2026-09-15T00:00:00+00:00", later=False)]); raise SystemExit("the F6 assert did not fire")
    except AssertionError: pass
    print("selftest ok")

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "selftest": selftest()
    elif m in ("probe", "count", "grain", "table") and len(sys.argv) > 2: {"probe": probe, "count": count, "grain": grain, "table": table}[m](sys.argv[2])
    else: print(__doc__); sys.exit(2)
