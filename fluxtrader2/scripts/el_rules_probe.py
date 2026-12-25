# EL: the two venues' own closed-hours rule pages (text), and whether 5m history is SERVED for the plain weekends (counts only).
import json, re, html, urllib.request, urllib.error, os, datetime as dt
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", "Accept-Language": "en"}
os.makedirs("/tmp/el_rules", exist_ok=True)
def raw(url, data=None):
    h = dict(UA); 
    if data is not None: h["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h, data=(json.dumps(data).encode() if data is not None else None)), timeout=40) as r: return r.read()
for name, url in [("okx_stock_perpetuals", "https://www.okx.com/en-us/help/stock-perpetuals"),
                  ("okx_stock_perpetuals_global", "https://www.okx.com/help/stock-perpetuals"),
                  ("bitget_tradfi_overview", "https://www.bitget.com/support/articles/12560603845668")]:
    try:
        b = raw(url); open(f"/tmp/el_rules/{name}_20261225.html", "wb").write(b)
        t = b.decode("utf-8", "replace")
        t = re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", " ", t); t = re.sub(r"<(p|li|h\d|tr|br|div)[^>]*>", "\n", t); t = re.sub(r"<[^>]+>", " ", t)
        t = html.unescape(re.sub(r"[ \t]+", " ", t)); t = re.sub(r"\n\s*\n+", "\n", t)
        open(f"/tmp/el_rules/{name}_20261225.txt", "w").write(t)
        print("OK", name, len(b), "bytes,", len(t), "chars of text")
    except urllib.error.HTTPError as e: print("HTTP", e.code, name)
    except Exception as e: print("ERR", name, repr(e)[:150])
ms = lambda s: int(dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
for day in ("2026-05-17 20:00", "2026-07-19 20:00", "2026-09-13 20:00"):      # the six hours around a plain weekend's reopening
    a, b = ms(day), ms(day) + 6 * 3_600_000
    for v, f in [("okx", lambda: len(json.loads(raw(f"https://www.okx.com/api/v5/market/history-candles?instId=NVDA-USDT-SWAP&bar=5m&after={b}&before={a - 1}&limit=100"))["data"])),
                 ("bitget", lambda: len(json.loads(raw(f"https://api.bitget.com/api/v2/mix/market/history-candles?symbol=NVDAUSDT&productType=USDT-FUTURES&granularity=5m&startTime={a}&endTime={b}&limit=100")).get("data") or [])),
                 ("hyperliquid", lambda: len(json.loads(raw("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": "xyz:NVDA", "interval": "5m", "startTime": a, "endTime": b - 1}})))),
                 ("hyperliquid 15m", lambda: len(json.loads(raw("https://api.hyperliquid.xyz/info", {"type": "candleSnapshot", "req": {"coin": "xyz:NVDA", "interval": "15m", "startTime": a, "endTime": b - 1}}))))]:
        try: print(day, v, "5m bars served of 72:" if "15m" not in v else "15m bars served of 24:", f())
        except Exception as e: print(day, v, "ERR", repr(e)[:120])
