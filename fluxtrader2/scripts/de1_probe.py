#!/usr/bin/env python3
"""Decision DE1's source audit, step 1 (PLAN P8, 2026-11-28): which free source answers with DAILY circulating supply or market cap back
to 2023-05? One or two requests a source a coin, six coins; no price is joined to anything; stdlib only (run on the work VM).
    python3 scripts/de1_probe.py > output/de1/probe.json"""
import json
import sys
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "fluxtrader2-research/1.0 (source audit; python-urllib)", "Accept": "application/json"}
A, B = 1683072000, 1685577600            # 2023-05-03 … 2023-06-01 UTC
COINS = [  # (base, coingecko id, coinpaprika id, coincap id, coinmarketcap id) — three members of 2023, three coins new in 2025–26
    ("ARB", "arbitrum", "arb-arbitrum", "arbitrum", 11841), ("CFX", "conflux-token", "cfx-conflux-network", "conflux-network", 7334), ("PEPE", "pepe", "pepe-pepe", "pepe", 24478),
    ("HYPE", "hyperliquid", "hype-hyperliquid", "hyperliquid", 32196), ("PUMP", "pump-fun", "pump-pumpfun", "pump-fun", 36507), ("ZORA", "zora", "zora-zora", "zora", 35931)]


def get(u, headers=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=headers or UA), timeout=40) as r:
            body = r.read()
            return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400]
    except Exception as e:                                     # noqa: BLE001
        return -1, repr(e).encode()


def shape(body):
    """What came back, without the values: keys, lengths, the first and last stamp of any series."""
    try:
        j = json.loads(body)
    except Exception:                                          # noqa: BLE001
        return {"text": body[:300].decode("utf-8", "replace")}
    out = {}
    if isinstance(j, dict):
        for k, v in j.items():
            if isinstance(v, list) and v and isinstance(v[0], list):
                out[k] = {"n": len(v), "first": v[0][0], "last": v[-1][0]}
            elif isinstance(v, list):
                out[k] = {"n": len(v), "first": v[0] if v else None, "last": v[-1] if v else None}
            elif isinstance(v, dict):
                out[k] = {"keys": sorted(v)[:40]}
            else:
                out[k] = v if not isinstance(v, str) or len(v) < 200 else v[:200]
    elif isinstance(j, list):
        out = {"n": len(j), "first": j[0] if j else None, "last": j[-1] if j else None}
    return out


def main():
    rows = []
    for base, cg, cp, cc, cmc in COINS:
        probes = {
            "coingecko market_chart/range 2023-05 (market_caps)": f"https://api.coingecko.com/api/v3/coins/{cg}/market_chart/range?vs_currency=usd&from={A}&to={B}",
            "coingecko market_chart days=max": f"https://api.coingecko.com/api/v3/coins/{cg}/market_chart?vs_currency=usd&days=max&interval=daily",
            "coingecko history 03-05-2023 (snapshot)": f"https://api.coingecko.com/api/v3/coins/{cg}/history?date=03-05-2023&localization=false",
            "coingecko circulating_supply_chart": f"https://api.coingecko.com/api/v3/coins/{cg}/circulating_supply_chart?days=max",
            "coinpaprika historical 2023-05 1d": f"https://api.coinpaprika.com/v1/tickers/{cp}/historical?start=2023-05-03&end=2023-06-01&interval=1d",
            "coinpaprika historical last 30d": f"https://api.coinpaprika.com/v1/tickers/{cp}/historical?start={time.strftime('%Y-%m-%d', time.gmtime(time.time() - 30 * 86400))}&interval=1d",
            "coincap v2 history 2023-05": f"https://api.coincap.io/v2/assets/{cc}/history?interval=d1&start={A * 1000}&end={B * 1000}",
            "coinmarketcap data-api historical 2023-05 (the site's own endpoint, undocumented)": f"https://api.coinmarketcap.com/data-api/v3/cryptocurrency/historical?id={cmc}&convertId=2781&timeStart={A}&timeEnd={B}",
            "messari sply.circ 2023-05": f"https://data.messari.io/api/v1/assets/{base.lower()}/metrics/sply.circ/time-series?start=2023-05-03&end=2023-06-01&interval=1d",
            "defillama coins chart (price only, for the record)": f"https://coins.llama.fi/chart/coingecko:{cg}?start={A}&span=5&period=1d",
        }
        for name, u in probes.items():
            st, body = get(u)
            rows.append({"coin": base, "probe": name, "url": u, "status": st, "bytes": len(body), "shape": shape(body) if st == 200 else {"text": body[:300].decode("utf-8", "replace")}})
            print(f"{base:5s} {st:4d} {name}", file=sys.stderr, flush=True)
            time.sleep(7 if "coingecko" in name else 1.5)
    json.dump({"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rows": rows}, sys.stdout, indent=1, default=str)


if __name__ == "__main__":
    main()
