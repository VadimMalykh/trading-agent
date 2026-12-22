"""Decision EB1's audit (2026-12-22): the Asian stock perpetuals — what trades, since when, under which closed-hours rule, and what
could hedge them. METADATA ONLY: the exchange's public contract list (`exchangeInfo`: names, types, onboard stamps, status), the
exchange's own FAQ text on the stock perpetuals (re-fetched, compared with 2026-12-04's), and announcement TITLES. No bar, no price,
no volume, no funding, no quote of any name on any day is read or fetched — these names' whole lives are inside F6.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/eb1_asia_audit.py
→ output/tradfi/eb1_asia_audit.json, data/raw/external/binance_tradfi_rules/{exchangeinfo_tradfi,faq_tradfi}_<date>.*
"""
import difflib
import hashlib
import json
import re
import runpy
import time
import urllib.request
from pathlib import Path

import pandas as pd

RULES = Path("data/raw/external/binance_tradfi_rules")
OUT = Path("output/tradfi")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", "clienttype": "web", "lang": "en"}
FAQ_CODE, FAQ_OLD = "fe7dcdf24f1943d98b368f5f9f744398", RULES / "faq_tradfi_20261204.txt"
FUND_HINTS = ("EWY", "EWT", "EWH", "EWJ", "FXI", "KWEB", "MCHI", "ASHR", "EEM", "INDA", "EWZ", "VWO", "AAXJ", "TSM", "BABA", "PDD", "JD", "BIDU", "NIO", "LI", "XPEV", "TCEHY", "CPNG")
WORDS = r"hong kong|taiwan|korea|china|shanghai|shenzhen|hkex|twse|krx|trading hours|non-trading|closed|ewma|order book|price band|index price|holiday"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
        return r.read()


def main():
    RULES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    day = time.strftime("%Y%m%d")
    rec = {"audit": "EB1", "at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"}
    # ---- 1. the contract list
    raw = get("https://fapi.binance.com/fapi/v1/exchangeInfo")
    info = json.loads(raw)
    rows = [s for s in info["symbols"] if s.get("contractType") == "TRADIFI_PERPETUAL" or s.get("underlyingType") not in ("COIN", None)]
    keep = ("symbol", "pair", "contractType", "status", "underlyingType", "underlyingSubType", "onboardDate", "deliveryDate", "quoteAsset", "marginAsset")
    slim = [{k: s.get(k) for k in keep} for s in rows]
    p = RULES / f"exchangeinfo_tradfi_{day}.json"
    p.write_text(json.dumps(slim, indent=0))
    d = pd.DataFrame(slim)
    d["onboard"] = pd.to_datetime(d.onboardDate, unit="ms", utc=True)
    d["sub"] = d.underlyingSubType.map(lambda v: ",".join(v) if isinstance(v, list) else str(v))
    print(f"exchangeInfo: {len(info['symbols'])} symbols, {len(d)} not plain coin contracts; saved {p} md5 {hashlib.md5(p.read_bytes()).hexdigest()}")
    print(d.groupby(["contractType", "underlyingType", "quoteAsset", "status"]).agg(n=("symbol", "size"), first=("onboard", "min"), last=("onboard", "max")).to_string())
    rec["types"] = {f"{a}|{b}|{c}|{e}": int(n) for (a, b, c, e), n in d.groupby(["contractType", "underlyingType", "quoteAsset", "status"]).size().items()}
    asia = d[~d.underlyingType.isin(["EQUITY", "COMMODITY", "COIN"])].sort_values(["underlyingType", "onboard", "symbol"])
    print("\nevery contract whose underlying type is not EQUITY / COMMODITY / COIN:")
    print(asia[["underlyingType", "symbol", "quoteAsset", "status", "onboard", "sub"]].to_string(index=False))
    rec["other_types"] = [{"type": r.underlyingType, "symbol": r.symbol, "quote": r.quoteAsset, "status": r.status, "onboard": f"{r.onboard:%Y-%m-%d %H:%M}", "sub": r.sub} for r in asia.itertuples()]
    eq = d[d.underlyingType == "EQUITY"]
    print(f"\nEQUITY sub-types: {eq['sub'].value_counts().to_dict()}")
    hint = eq[eq.symbol.map(lambda s: any(s == h + q for h in FUND_HINTS for q in ("USDT", "USDC")))].sort_values("onboard")
    print("EQUITY rows that could carry a country (US-listed funds / ADRs, by name):")
    print(hint[["symbol", "status", "onboard", "sub"]].to_string(index=False))
    rec["hedge_candidates"] = [{"symbol": r.symbol, "status": r.status, "onboard": f"{r.onboard:%Y-%m-%d %H:%M}", "sub": r.sub} for r in hint.itertuples()]
    print("every EQUITY name (names only):", " ".join(sorted(eq.symbol)))
    # ---- 2. the FAQ, today's against 2026-12-04's
    art = runpy.run_path("scripts/dk1_rules.py", run_name="dk1_rules")["article"]
    txt = art(FAQ_CODE, "faq_tradfi")
    if txt is None:
        print("\nFAQ: NOT FETCHED")
        rec["faq"] = "not fetched"
    else:
        new_md5 = hashlib.md5(txt.encode()).hexdigest()
        old = FAQ_OLD.read_text() if FAQ_OLD.exists() else ""
        rec["faq"] = {"md5_today": new_md5, "md5_1204": hashlib.md5(old.encode()).hexdigest() if old else None, "chars": len(txt), "same": txt == old}
        print(f"\nFAQ today: {len(txt)} chars, md5 {new_md5}; 2026-12-04's: {len(old)} chars, md5 {rec['faq']['md5_1204']}; identical: {txt == old}")
        if old and txt != old:
            print("---- the diff (2026-12-04 → today):")
            for ln in difflib.unified_diff(old.splitlines(), txt.splitlines(), lineterm="", n=0):
                print("   ", ln[:600])
        print("---- today's lines that name a market, hours, the index or a band:")
        for ln in txt.splitlines():
            if re.search(WORDS, ln, flags=re.I):
                print("   ", ln.strip()[:900])
    # ---- 3. announcement titles
    hits = []
    for cat in (48, 49):                                             # new listings; latest news
        for page in range(1, 9):
            try:
                j = json.loads(get(f"https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={cat}&pageNo={page}&pageSize=50"))
            except Exception as e:                                   # noqa: BLE001
                print("announcements ERR", cat, page, repr(e)[:120])
                break
            arts = [a for c in (j.get("data") or {}).get("catalogs") or [] for a in c.get("articles") or []]
            if not arts:
                break
            for a in arts:
                if re.search(r"equit|stock|tradfi|hong kong|taiwan|korea|china|pre-market|trading hours|holiday", a.get("title", ""), flags=re.I):
                    hits.append({"cat": cat, "date": f"{pd.Timestamp(a.get('releaseDate', 0), unit='ms', tz='UTC'):%Y-%m-%d}", "code": a.get("code"), "title": a.get("title")})
            time.sleep(0.4)
    print(f"\nannouncement titles naming stocks / a market / hours ({len(hits)}):")
    for h in sorted(hits, key=lambda h: h["date"]):
        print("   ", h["date"], h["code"], "|", h["title"][:230])
    rec["announcements"] = hits
    (OUT / "eb1_asia_audit.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\nwritten {OUT / 'eb1_asia_audit.json'}")


if __name__ == "__main__":
    main()
