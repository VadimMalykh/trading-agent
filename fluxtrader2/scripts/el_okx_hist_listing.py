# EL: does OKX publish HISTORICAL ORDER BOOKS for a stock perpetual? A listing only (file names and sizes) — nothing downloaded.
import json, urllib.request, urllib.error, datetime as dt
UA = {"User-Agent": "Mozilla/5.0"}
ms = lambda s: int(dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
for module, what in (("4", "order book, 400 levels"), ("5", "order book, 5000 levels"), ("6", "order book, 50 levels"), ("1", "trades")):
    for key in ("instFamilyList=NVDA-USDT", "instIdList=NVDA-USDT-SWAP"):
        url = f"https://www.okx.com/api/v5/public/market-data-history?module={module}&instType=SWAP&{key}&dateAggrType=daily&begin={ms('2026-09-12')}&end={ms('2026-09-14')}"
        try:
            d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
            files = [(g.get("filename"), g.get("sizeMB"), g.get("dateTs")) for x in d.get("data", []) for det in x.get("details", []) for g in det.get("groupDetails", [])]
            print(what, "|", key.split("=")[0], "| code", d.get("code"), d.get("msg", "")[:80], "| files", len(files), files[:3])
        except urllib.error.HTTPError as e: print(what, key.split("=")[0], "HTTP", e.code, e.read()[:160])
        except Exception as e: print(what, key.split("=")[0], "ERR", repr(e)[:140])
