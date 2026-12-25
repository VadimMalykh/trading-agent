import json, os, collections, statistics as st
D = "output/elvenue/el_cells/"   # run from fluxtrader2/ in the image: described rows after the table, volume only
C = [json.load(open(D + f)) for f in sorted(os.listdir(D)) if "__" in f]
print("cells", len(C))
for v in ("binance", "hyperliquid", "lighter", "bitget"):
    cs = [c for c in C if c["venue"] == v]
    un = [c for c in cs if c["bars"] == 0]
    print(f"\n{v}: unserved {len(un)} by weekend", dict(sorted(collections.Counter(c['sat'] for c in un).items())))
    print("   unserved by base", dict(collections.Counter(c['base'] for c in un).most_common(40)))
    print("   errors", collections.Counter(c['err'] for c in cs if c['err']).most_common(3))
    part = [c for c in cs if 0 < c["bars"] < 50]; print("   partial windows", len(part), collections.Counter(c['bars'] for c in part).most_common(5))
    z = [c for c in cs if c["bars"] > 0 and not c["sat_usd"]]; print("   served, Saturday zero:", [(c['base'], c['sat'], c['bars']) for c in z][:20])
# the three that go on: per base, median entry-hour and exit-hour dollars (thousands), and the venue's share of Binance on the same cell
bn = {(c["base"], c["sat"]): c for c in C if c["venue"] == "binance" and c["bars"] > 0}
for v in ("hyperliquid", "okx", "bitget", "bybit"):
    agg = collections.defaultdict(list)
    for c in C:
        if c["venue"] == v and c["bars"] > 0: agg[c["base"]].append(c)
    rows = []
    for b, cs in agg.items():
        e = st.median((c["entry"] or 0) for c in cs); x = st.median((c["exit"] or 0) for c in cs)
        r = [((c["entry"] or 0) / bn[(b, c["sat"])]["entry"]) for c in cs if (b, c["sat"]) in bn and bn[(b, c["sat"])]["entry"]]
        rows.append((b, len(cs), round(e / 1e3), round(x / 1e3), round(st.median(r), 2) if r else None))
    print(f"\n{v}: base, weekends, median entry-hour k$, exit-hour k$, median share of Binance's entry hour")
    print("  ", sorted(rows, key=lambda r: -r[2]))
# the three together against Binance, weekend by weekend (entry hour, same cells)
print("\nentry-hour dollars, sum over bases, M$: binance | hyperliquid | okx | bitget | (three)/binance")
for s in sorted({c["sat"] for c in C}):
    t = {v: sum((c["entry"] or 0) for c in C if c["venue"] == v and c["sat"] == s) / 1e6 for v in ("binance", "hyperliquid", "okx", "bitget")}
    print("  ", s, " | ".join(f"{t[v]:7.1f}" for v in t), f"| {(t['hyperliquid'] + t['okx'] + t['bitget']) / t['binance']:.2f}")
