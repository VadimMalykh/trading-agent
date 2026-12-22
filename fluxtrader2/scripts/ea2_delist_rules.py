"""Decision EA2's audit, step (a) (2026-12-22): the exchange's own words on how a USDⓈ-M perpetual is delisted — the settlement time,
the settlement price, from when new positions are refused. The bodies of the delisting notices behind the frozen lists' `perp_delist`
rows (`ft2/notices_f14.csv`, `ft2/notices_f5.csv`), fetched once by their article code and saved raw. TEXT ONLY — no bar, no price.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/ea2_delist_rules.py
→ data/raw/external/binance_delist_rules/<code>.txt, output/delist/rules.csv (code, release, title, symbol, settle_utc), the sentences printed
"""
import html
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/external/binance_delist_rules")
OUT = Path("output/delist")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", "clienttype": "web", "lang": "en"}
KEY = r"settle|new position|open new|mark price|price index|index price|funding|insurance|leverage|reduce|close (all|any|their|your) |max"


def text_of(node, out):
    if isinstance(node, dict):
        if isinstance(node.get("text"), str):
            out.append(node["text"])
        for c in node.get("child", []) or []:
            text_of(c, out)
        if node.get("tag") in ("p", "li", "h1", "h2", "h3", "h4", "tr", "br", "div"):
            out.append("\n")
        if node.get("tag") in ("td", "th"):
            out.append(" | ")
    elif isinstance(node, list):
        for c in node:
            text_of(c, out)


def body(code: str) -> tuple[str, dict]:
    p = RAW / f"{code}.json"
    if not p.exists():
        url = f"https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode={code}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            p.write_bytes(r.read())
        time.sleep(0.5)
    d = json.loads(p.read_bytes()).get("data") or {}
    b = d.get("body") or d.get("content") or ""
    try:
        out = []
        text_of(json.loads(b), out)
        txt = "".join(out)
    except Exception:                                                 # noqa: BLE001
        txt = re.sub(r"<[^>]+>", " ", b)
    txt = html.unescape(re.sub(r"\n\s*\n+", "\n", txt))
    (RAW / f"{code}.txt").write_text(txt)
    return txt, d


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ev = pd.concat([pd.read_csv("ft2/notices_f14.csv"), pd.read_csv("ft2/notices_f5.csv")], ignore_index=True)
    ev = ev[ev.kind == "perp_delist"].sort_values("t0")
    print(f"perp_delist rows {len(ev)} on {ev.code.nunique()} notices, {ev.symbol.nunique()} contracts")
    rows, shown = [], 0
    for code, g in ev.groupby("code", sort=False):
        try:
            txt, d = body(code)
        except Exception as e:                                        # noqa: BLE001
            print("ERR", code, repr(e)[:150])
            continue
        times = re.findall(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})(?::\d{2})?\s*\(UTC\)", txt)
        print(f"\n===== {str(g.t0.iloc[0])[:16]} | {code} | {g.title.iloc[0][:150]} | chars {len(txt)} | names {list(g.symbol)} | times {sorted(set(times))}")
        for s in g.symbol:
            base = s[:-4]
            near = [m.group(1) for m in re.finditer(rf"{re.escape(s)}[^\n]{{0,200}}?(\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}})", txt)]
            rows.append({"code": code, "release": g.t0.iloc[0], "symbol": s, "base": base, "settle_utc": near[0] if near else (times[0] if len(set(times)) == 1 else ""),
                         "all_times": ";".join(sorted(set(times)))})
        if shown < 4 or g.t0.iloc[0] > "2026-06":
            shown += 1
            print(txt[:3500])
        else:
            for ln in txt.splitlines():
                if re.search(KEY, ln, flags=re.I):
                    print("   ", ln.strip()[:500])
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "rules.csv", index=False)
    print(f"\nrows {len(r)}; with a settlement time {int((r.settle_utc != '').sum())}; written {OUT / 'rules.csv'}")
    print(r[["release", "symbol", "settle_utc", "all_times"]].to_string(index=False))


if __name__ == "__main__":
    main()
