# EL (i): contract LISTS only — no bar, no price column kept. Standard library.
import json, urllib.request, time, sys
UA = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
def get(url, data=None, t=30):
    req = urllib.request.Request(url, headers=UA, data=(json.dumps(data).encode() if data is not None else None))
    with urllib.request.urlopen(req, timeout=t) as r: return json.loads(r.read())
def tryit(name, f):
    try:
        out = f(); print("OK  ", name, out if isinstance(out, str) else ""); return out
    except Exception as e:
        print("FAIL", name, repr(e)[:160]); return None
def hl():
    dexs = get("https://api.hyperliquid.xyz/info", {"type": "perpDexs"})
    json.dump(dexs, open("hl_perpdexs.json", "w"))
    names = [d["name"] for d in dexs if d]
    out = []
    for n in names:
        m = get("https://api.hyperliquid.xyz/info", {"type": "meta", "dex": n})
        json.dump(m, open(f"hl_meta_{n}.json", "w"))
        out.append(f"{n}:{len(m.get('universe', []))}")
    return "dexs " + " ".join(out)
def bybit():
    rows, cur = [], ""
    while True:
        d = get("https://api.bybit.com/v5/market/instruments-info?category=linear&limit=1000" + (f"&cursor={cur}" if cur else ""))
        rows += d["result"]["list"]; cur = d["result"].get("nextPageCursor") or ""
        if not cur: break
    json.dump(rows, open("bybit_linear.json", "w")); return f"{len(rows)} linear"
def okx():
    d = get("https://www.okx.com/api/v5/public/instruments?instType=SWAP"); json.dump(d, open("okx_swap.json", "w")); return f"{len(d['data'])} swaps"
def bitget():
    d = get("https://api.bitget.com/api/v2/mix/market/contracts?productType=USDT-FUTURES"); json.dump(d, open("bitget_usdt.json", "w")); return f"{len(d['data'])} contracts"
def mexc():
    d = get("https://contract.mexc.com/api/v1/contract/detail"); json.dump(d, open("mexc_contracts.json", "w")); return f"{len(d['data'])} contracts"
def gate():
    d = get("https://api.gateio.ws/api/v4/futures/usdt/contracts"); json.dump(d, open("gate_usdt.json", "w")); return f"{len(d)} contracts"
def kraken():
    d = get("https://futures.kraken.com/derivatives/api/v3/instruments"); json.dump(d, open("kraken_fut.json", "w")); return f"{len(d['instruments'])} instruments"
def bitmex():
    d = get("https://www.bitmex.com/api/v1/instrument/active"); json.dump(d, open("bitmex_active.json", "w")); return f"{len(d)} active"
def aster():
    d = get("https://fapi.asterdex.com/fapi/v1/exchangeInfo"); json.dump(d, open("aster_info.json", "w")); return f"{len(d['symbols'])} symbols"
def lighter():
    d = get("https://mainnet.zklighter.elliot.ai/api/v1/orderBooks"); json.dump(d, open("lighter_books.json", "w")); return f"{len(d.get('order_books', []))} books"
for n, f in [("hyperliquid", hl), ("bybit", bybit), ("okx", okx), ("bitget", bitget), ("mexc", mexc), ("gate", gate), ("kraken", kraken), ("bitmex", bitmex), ("aster", aster), ("lighter", lighter)]:
    tryit(n, f)
