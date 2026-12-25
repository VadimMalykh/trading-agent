"""R126: the names file, from OKX's instrument list as saved 2026-12-25 (decision EL) — the 29 `<BASE>-USDT-SWAP` rows of R109's stocks,
with OKX's own listing time. No price is in the list. Prints the file's md5 and the plan's counts."""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
SRC = Path("data/raw/external/venue_lists_20261225/okx_swap.json")
DST = Path("ft2/r126_okx_names_20261225.csv")
f5 = list(csv.DictReader(open("ft2/f5_contract_types.csv")))
bases = sorted(r["symbol"][:-4] for r in f5 if r["contract_type"] == "TRADIFI_PERPETUAL" and r["underlying_type"] == "EQUITY")
d = json.loads(SRC.read_text())
rows = {x["instId"]: x for x in (d["data"] if isinstance(d, dict) else d)}
out = ["symbol,base,binance,list_time_ms,ct_val,ct_mult,ct_val_ccy,tick_sz,lot_sz"]
for b in bases:
    r = rows[f"{b}-USDT-SWAP"]
    assert r["instType"] == "SWAP" and r["settleCcy"] == "USDT" and r["ctValCcy"] == b
    out.append(f"{b}-USDT-SWAP,{b},{b}USDT,{r['listTime']},{r['ctVal']},{r['ctMult']},{r['ctValCcy']},{r['tickSz']},{r['lotSz']}")
if not DST.exists():
    DST.write_text("\n".join(out) + "\n")
print(len(bases), "names; source md5", hashlib.md5(SRC.read_bytes()).hexdigest(), "; file md5", hashlib.md5(DST.read_bytes()).hexdigest())
if "--plan" in sys.argv:
    from ft2 import okxwk
    okxwk.NAMES_MD5 = hashlib.md5(DST.read_bytes()).hexdigest()
    nm = okxwk.names()
    p = okxwk.plan_of(nm, frozen=False)
    print({"names": p.symbol.nunique(), "cells": len(p), "weekends": p.saturday.nunique()}, "a weekend:", p.groupby("saturday").size().tolist())
    e = okxwk.early_plan(nm)
    print("before 2026-05-16:", {"cells": len(e), "weekends": e.saturday.nunique()}, e.groupby("saturday").size().tolist())
