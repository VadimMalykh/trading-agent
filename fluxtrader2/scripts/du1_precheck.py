"""DU1, before the launch: are the files the run reads on this machine, with the columns and md5 it asks for? Reads NO price and NO fill row —
schemas, md5 and presence only. Prints PRECHECK PASS / FAIL."""
import hashlib
import json

import pyarrow.parquet as pq

from ft2 import hedgebuy as hg

ok = True
for seg in hg.SAMPLES:
    f, md5 = hg.FILLS[seg]
    got = hashlib.md5(f.read_bytes()).hexdigest() if f.exists() else None
    cols = set(pq.read_schema(f).names) if f.exists() else set()
    miss = [c for c in ("id", "t", "symbol", "side", "size", "entry_t", "exit_t", "gross_bps", "mkt_bps", "net_bps", "hedged_net_bps", "hold") if c not in cols]
    g = f.parent / "gate.json"
    gk = set(json.loads(g.read_text())) if g.exists() else set()
    fc = hg.FORECASTS[seg]
    fcols = set(pq.read_schema(fc).names) if fc.exists() else set()
    line = got == md5 and not miss and {"mean", "se", "trades"} <= gk and {"t", "symbol"} <= fcols
    print(f"{seg}: fills md5 {'as pinned' if got == md5 else got}; columns missing {miss}; gate.json {'ok' if {'mean', 'se', 'trades'} <= gk else 'MISSING'}; forecast {fc} {'ok' if {'t', 'symbol'} <= fcols else 'MISSING'}")
    ok &= line
    try:
        L = hg.read_list(seg)
        print(f"   the list's md5 as registered, {L['symbol'].nunique()} names, {L['block'].nunique()} blocks")
    except ValueError as e:
        print(f"   {e}")
        ok = False
p4 = hg.OUT / "days.parquet"
got = hashlib.md5(p4.read_bytes()).hexdigest() if p4.exists() else None
print(f"DH4's days.parquet: {'as pinned' if got == hg.DH4_DAYS_MD5 else got}")
ok &= got == hg.DH4_DAYS_MD5
print(f"the output stands already: {(hg.OUT_DU1 / 'read.md').exists()}")
print("PRECHECK PASS" if ok and not (hg.OUT_DU1 / "read.md").exists() else "PRECHECK FAIL")
