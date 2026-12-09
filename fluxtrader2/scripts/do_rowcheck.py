"""Decision DO's Data line: after `ft2 notices bars --fetch --tags f5` the fingerprint's extent rule reads a name whose fetched months were
HOLES inside its old extent as 'changed'. R78's finer statement (`krlist.rowcheck`): every old row of such a name, re-derived from its
pre-existing zips, is in the slice now with identical prices and volumes. PASS on every changed name = the ingest stands; else void.
A fingerprint that passed has no changed name and passes here trivially. No price is printed: counts and the largest difference.
    PYTHONPATH=. python scripts/do_rowcheck.py        # reads output/notices/fingerprint_check.json, writes output/notices/rowcheck_f5.json
"""
import json, sys, time
from pathlib import Path
from ft2 import data, krlist

p = Path("output/notices/fingerprint_check.json")
chk = json.loads(p.read_text()) if p.exists() else {"changed": [], "pass": True}
changed = [c["symbol"] for c in chk["changed"]]
out = {"fingerprint_pass": chk.get("pass"), "changed_by_extent_rule": changed, "why": {c["symbol"]: c.get("why") for c in chk["changed"]}, "rowcheck": {}}
for s in changed:                                                   # the new files: the zips this chain wrote (the last six hours); the rest are the OLD ones
    d = data.EXT / "klines" / s
    new = {f.name for f in d.glob(f"{s}-5m-*.zip") if time.time() - f.stat().st_mtime < 6 * 3600}
    out["rowcheck"][s] = krlist.rowcheck(s, new)
out["pass"] = all(r["pass"] for r in out["rowcheck"].values()) and not any(c.get("why") == "missing after" for c in chk["changed"])
Path("output/notices/rowcheck_f5.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
sys.exit(0 if out["pass"] else 2)
