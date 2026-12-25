# Decision EM2 (2026-12-25): Hyperliquid `xyz`'s HOURLY bars of the stock perpetuals, saved before the venue's API drops them
# (it serves the last 5,000 hours of an interval and nothing older) — SEALED: written raw, read by no code.
# Run once from fluxtrader2/ in the image (the laptop reaches api.hyperliquid.xyz):
#     python scripts/em2_hl_seal.py data/raw/external/venue_lists_20261225/overlap_all.json
# What this file does with a response: writes its bytes as they came; reads each bar's OPENING TIME ("t") alone, to count the
# bars and to assert that none opens at or after 2026-09-15 00:00 UTC. No price or volume field is read, printed or kept
# anywhere but in the raw file. The root is refused if it exists: it is written once.
# NOT a read and no licence for one: no code may open these files until a registration of Vadim's names this root.
import hashlib, json, os, sys, time, urllib.request, datetime as dt

ROOT = "data/raw/external/hl_xyz_1h_sealed"
API = "https://api.hyperliquid.xyz/info"
A = int(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)      # asked from here; the API answers from its first served hour
F6 = int(dt.datetime(2026, 9, 15, tzinfo=dt.timezone.utc).timestamp() * 1000)    # nothing that opens at or after this

def post(payload):
    req = urllib.request.Request(API, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}, data=json.dumps(payload).encode())
    with urllib.request.urlopen(req, timeout=60) as r: return r.read()

def times(raw: bytes) -> list[int]:
    return [int(b["t"]) for b in json.loads(raw)]          # the one field read

def main(overlap_path):
    names = [n["symbol"] for n in json.load(open(overlap_path))["hyperliquid"]]
    assert len(names) == 27 and all(n.startswith("xyz:") for n in names), names
    if os.path.exists(ROOT): sys.exit(f"{ROOT} exists: sealed once, not written again")
    os.makedirs(ROOT)
    lines, sums = [], []
    for coin in names:
        raw = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h", "startTime": A, "endTime": F6 - 1}})
        ts = times(raw)
        assert all(t < F6 for t in ts), f"{coin}: a bar of F6 came back"
        assert ts == sorted(ts) and len(set(ts)) == len(ts), f"{coin}: bars out of order or repeated"
        f = f"{coin.replace(':', '_')}_1h.json"
        open(f"{ROOT}/{f}", "wb").write(raw)
        md5 = hashlib.md5(raw).hexdigest(); sums.append(f"{md5}  {f}")
        iso = lambda t: dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        gaps = sum(1 for a, b in zip(ts, ts[1:]) if b - a != 3_600_000)
        lines.append(f"{coin:12s} bars {len(ts):5d}  first {iso(ts[0]) if ts else '-':16s}  last {iso(ts[-1]) if ts else '-':16s}  steps not one hour {gaps:3d}  bytes {len(raw):8d}  md5 {md5}")
        print(lines[-1], flush=True); time.sleep(0.3)
    open(f"{ROOT}/MD5SUMS", "w").write("\n".join(sums) + "\n")
    open(f"{ROOT}/SEALED.txt", "w").write(
        "SEALED 2026-12-25 (fluxtrader2, decision EM2; PLAN P8). Hyperliquid xyz hourly bars, raw API answers, saved because the\n"
        "venue's API keeps 5,000 hours and drops the rest. No code may open these files until a registration of Vadim's names this\n"
        "root. Written by scripts/em2_hl_seal.py, which read the bars' opening times alone.\n\n" + "\n".join(lines) + "\n")
    for f in os.listdir(ROOT): os.chmod(f"{ROOT}/{f}", 0o444)
    print("sealed", len(names), "files under", ROOT)

if __name__ == "__main__":
    main(sys.argv[1])
