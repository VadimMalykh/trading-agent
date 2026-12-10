"""DH4, before the launch: are the tables the measurement reads on this machine, with the columns it asks for? Reads NO price, rate or cost —
the parquet files' schemas and the symbols' presence only. Prints PRECHECK PASS / FAIL."""
import importlib.util

import pyarrow.parquet as pq

from ft2 import data, hedgebuy as hg
from ft2.cost import DAILY, DAILY_PRE, DAILY_WIDE

ok = True
for f, cols in ((DAILY, ["symbol", "day", "spread_cal_bps", f"imp_{hg.NOTIONAL}"]), (DAILY_PRE, ["symbol", "day", "spread_cal_bps", f"imp_{hg.NOTIONAL}"]),
                (DAILY_WIDE, ["symbol", "day", "spread_cal_bps", f"imp_{hg.NOTIONAL}"]), (data.PROC / "funding_archive.parquet", ["symbol", "ts", "rate"])):
    have = set(pq.read_schema(f).names) if f.exists() else set()
    miss = [c for c in cols if c not in have]
    print(f"{f}: {'ok' if f.exists() and not miss else 'MISSING ' + str(miss or 'the file')}")
    ok &= f.exists() and not miss
for slice_ in ("candles_5m", "candles_5m_archive"):
    p = data.PROC / slice_
    print(f"{slice_}: {'a directory' if p.is_dir() else 'a file' if (data.PROC / (slice_ + '.parquet')).exists() else 'ABSENT'}")
    ok &= p.is_dir() or (data.PROC / (slice_ + ".parquet")).exists()
sy = set(data.load("candles_5m", columns=["symbol"], symbols=hg.TWELVE)["symbol"].astype(str).unique())
print(f"the twelve with collector bars: {len(sy)} of 12 — missing {sorted(set(hg.TWELVE) - sy)}")
ok &= {"BTCUSDT", "ETHUSDT"} <= sy
fs = set(data.load("funding_archive", columns=["symbol"], symbols=hg.TWELVE)["symbol"].astype(str).unique())
print(f"the twelve with funding rows: {len(fs)} of 12 — missing {sorted(set(hg.TWELVE) - fs)}")
for seg in hg.SAMPLES:
    try:
        L = hg.read_list(seg)
        print(f"{seg}: the list's md5 as registered, {L['symbol'].nunique()} names, {L['block'].nunique()} blocks; span {hg.spans()[seg][0]} → {hg.spans()[seg][1]}")
    except ValueError as e:
        print(f"{seg}: {e}")
        ok = False
print(f"tabulate: {'present' if importlib.util.find_spec('tabulate') else 'ABSENT'}")
ok &= importlib.util.find_spec("tabulate") is not None
print(f"the output stands already: {(hg.OUT / 'read.md').exists()}")
print("PRECHECK PASS" if ok and not (hg.OUT / "read.md").exists() else "PRECHECK FAIL")
