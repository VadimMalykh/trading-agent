"""Decision EV (2027-01-01, Vadim's "brainstorm too"): two LABEL-FREE PROBES for the sweep's candidates - shapes, counts, clocks.
No registration, no rule, no price, no outcome, no funding RATE is read: of Polymarket's market lists only titles / slugs, start and
end clocks, the traded volume and the fee fields are taken (the payload's `outcomePrices`, `lastTradePrice`, `bestBid`, `bestAsk`
and the resolved outcome are never indexed); of a funding history only each row's time.

    python3 -I ev_probe.py poly            # Polymarket: the crypto "up or down" series - how many markets, since when, what volume, what fee
    python3 -I ev_probe.py hlfund          # Hyperliquid xyz: how far back the funding history of a stock perpetual is served (times only)
    python3 -I ev_probe.py okxfund         # OKX: the same for one stock swap (times only)

Nothing at or after 2026-09-15 00:00 UTC is COUNTED as history in hand (F6's days: printed apart, as "later").
"""
import json, sys, time, urllib.request, urllib.parse, datetime as dt, statistics as st

UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json", "Accept": "application/json"}
F6 = dt.datetime(2026, 9, 15, tzinfo=dt.timezone.utc)

def get(url, data=None, t=30):
    req = urllib.request.Request(url, headers=UA, data=(json.dumps(data).encode() if data is not None else None))
    with urllib.request.urlopen(req, timeout=t) as r: return json.loads(r.read())

def iso(s):
    if not s: return None
    try: return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception: return None

def poly():
    base = "https://gamma-api.polymarket.com"
    # 1. the recurring crypto series by slug guess + by search; only slug, title, recurrence, counts are printed
    seen = {}
    for off in range(0, 2000, 100):
        try: rows = get(f"{base}/series?limit=100&offset={off}")
        except Exception as e: print("series page", off, repr(e)[:100]); break
        if not rows: break
        for s in rows:
            t = (s.get("title") or "") + " " + (s.get("slug") or "")
            if any(k in t.lower() for k in ("up or down", "updown", "up-or-down", "bitcoin", "btc", "ethereum", "solana", "xrp", "above", "hit")):
                seen[s.get("slug")] = dict(title=s.get("title"), recurrence=s.get("recurrence"), ticker=s.get("ticker"), id=s.get("id"),
                                           volume=s.get("volume"), created=s.get("createdAt"), n_events=len(s.get("events") or []))
        time.sleep(0.2)
    print("series matched:", len(seen))
    for k, v in sorted(seen.items(), key=lambda kv: -(float(kv[1]["volume"] or 0)))[:40]: print("  ", k, v)
    # 2. closed markets of the hourly BTC series, paged by end date: counts by month, volume quantiles, fee fields (no price field read)
    for q in ("bitcoin up or down", "ethereum up or down"):
        by_month, vols, fees, first, last, n = {}, [], {}, None, None, 0
        for off in range(0, 6000, 500):
            url = f"{base}/markets?closed=true&limit=500&offset={off}&order=endDate&ascending=true&" + urllib.parse.urlencode({"slug_contains": q.replace(" ", "-")})
            try: rows = get(url)
            except Exception as e: print("markets", q, off, repr(e)[:100]); break
            if not rows: break
            for m in rows:
                if q.split()[0] not in (m.get("question") or "").lower(): continue
                e = iso(m.get("endDate")); n += 1
                if e is None: continue
                first = e if first is None or e < first else first; last = e if last is None or e > last else last
                key = e.strftime("%Y-%m") + (" later" if e >= F6 else "")
                by_month[key] = by_month.get(key, 0) + 1
                try: vols.append(float(m.get("volumeNum") or m.get("volume") or 0))
                except Exception: pass
                fk = json.dumps({k: m.get(k) for k in ("feesEnabled", "makerBaseFee", "takerBaseFee", "feeType") if k in m}, sort_keys=True)
                fees[fk] = fees.get(fk, 0) + 1
            time.sleep(0.2)
        print(f"\n'{q}': markets {n} | first end {first} | last end {last}")
        print("   by month:", dict(sorted(by_month.items())))
        if vols: vols.sort(); print("   volume USD: median", round(st.median(vols)), "| p10", round(vols[len(vols) // 10]), "| p90", round(vols[9 * len(vols) // 10]))
        print("   fee fields:", fees)

def poly2():
    """Closed EVENTS of the recurring crypto series, by series id: counts by month, per-event volume, fee fields. No price field read."""
    base = "https://gamma-api.polymarket.com"
    ids = {}
    for off in range(0, 2000, 100):
        rows = get(f"{base}/series?limit=100&offset={off}")
        if not rows: break
        for s in rows:
            sl = s.get("slug") or ""
            if any(sl.startswith(p) for p in ("btc-up-or-down", "eth-up-or-down", "sol-up-or-down", "xrp-up-or-down", "btc-multi-strikes",
                                              "bitcoin-hit-price", "bitcoin-neg-risk", "btc-neg-risk", "bitcoin-multi-strikes")): ids[sl] = s.get("id")
        time.sleep(0.15)
    print("series:", ids)
    for sl, sid in sorted(ids.items()):
        by_month, vols, fees, n, liq = {}, [], {}, 0, []
        for asc in ("true", "false"):                      # the oldest 500 and the newest 500 closed events: the span and both ends' volume
            try: rows = get(f"{base}/events?series_id={sid}&closed=true&limit=500&order=endDate&ascending={asc}")
            except Exception as e: print(sl, repr(e)[:100]); rows = []
            for ev in rows:
                e = iso(ev.get("endDate")); n += 1
                if e is None: continue
                key = ("oldest " if asc == "true" else "newest ") + e.strftime("%Y-%m") + (" later" if e >= F6 else "")
                by_month[key] = by_month.get(key, 0) + 1
                if asc == "false" or e < F6:
                    try: vols.append((e >= F6, float(ev.get("volume") or 0)))
                    except Exception: pass
                for m in (ev.get("markets") or [])[:1]:
                    fk = json.dumps({k: m.get(k) for k in ("feesEnabled", "makerBaseFee", "takerBaseFee", "feeType") if k in m}, sort_keys=True)
                    fk = ("later " if e >= F6 else "before ") + fk
                    fees[fk] = fees.get(fk, 0) + 1
            time.sleep(0.3)
        print(f"\n{sl} (id {sid}): events seen {n}")
        print("   ", dict(sorted(by_month.items())))
        for tag, flag in (("before F6", False), ("later", True)):
            v = sorted(x for f, x in vols if f == flag)
            if v: print(f"    event volume USD {tag}: n {len(v)} median {round(st.median(v))} p10 {round(v[len(v) // 10])} p90 {round(v[9 * len(v) // 10])}")
        print("    fee fields:", fees)

def hlfund():
    for coin in ("xyz:NVDA", "xyz:TSLA", "xyz:MSTR"):
        a = int(dt.datetime(2025, 9, 1, tzinfo=dt.timezone.utc).timestamp() * 1000); n = 0; first = last = None
        for _ in range(40):
            try: rows = get("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": coin, "startTime": a, "endTime": int(F6.timestamp() * 1000) - 1})
            except Exception as e: print(coin, repr(e)[:100]); break
            if not rows: break
            ts = [int(r["time"]) for r in rows]            # the time only
            n += len(ts); first = ts[0] if first is None else first; last = ts[-1]
            if len(ts) < 500: break
            a = ts[-1] + 1; time.sleep(0.3)
        f = lambda x: dt.datetime.fromtimestamp(x / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if x else None
        print(coin, "| funding rows before F6:", n, "| first", f(first), "| last", f(last))

def okxfund():
    for inst in ("NVDA-USDT-SWAP", "TSLA-USDT-SWAP"):
        n = 0; first = last = None; after = int(F6.timestamp() * 1000)
        for _ in range(30):
            try: d = get(f"https://www.okx.com/api/v5/public/funding-rate-history?instId={inst}&after={after}&limit=100").get("data") or []
            except Exception as e: print(inst, repr(e)[:100]); break
            if not d: break
            ts = [int(r["fundingTime"]) for r in d]        # the time only
            n += len(ts); last = max(ts) if last is None else last; first = min(ts); after = min(ts); time.sleep(0.25)
        f = lambda x: dt.datetime.fromtimestamp(x / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M") if x else None
        print(inst, "| funding rows before F6:", n, "| first", f(first), "| last", f(last))

if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    if m == "poly": poly()
    elif m == "poly2": poly2()
    elif m == "hlfund": hlfund()
    elif m == "okxfund": okxfund()
    else: print(__doc__); sys.exit(2)
