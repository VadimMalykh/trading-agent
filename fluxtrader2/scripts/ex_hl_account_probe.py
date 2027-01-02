"""Decision EX's "hl probe" (2027-01-02): what Hyperliquid's FREE per-address calls serve of an account's history — label-free.

Standard library only; the work VM. It asks the venue's public `info` endpoint about addresses the venue's own docs print as examples
(a protocol vault and the docs' example user; a child vault if the vault's own answer names one) and prints, per call: the HTTP status,
the row count, the key names, and the first and last CLOCK of what came back. It prints and keeps NO price, size, PnL or address list —
the summary written is counts, key names and clocks. Nothing is related to a later price; nothing here is a read.

  python scripts/ex_hl_account_probe.py            # → output/ex/hl_account_probe.json
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

INFO = "https://api.hyperliquid.xyz/info"
BOARD = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
UA = "ft2-probe/1"
DOCS = {"docs_vault": "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303", "docs_user": "0x31ca8395cf837de08b24da3f660e77761dfb974b"}
OLD = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
MID = int(datetime(2025, 6, 1, tzinfo=timezone.utc).timestamp() * 1000)
PAUSE = 2.0
OUT = Path("output/ex/hl_account_probe.json")


def clock(ms) -> str | None:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ms is not None else None


def post(body: dict) -> dict:
    req = urllib.request.Request(INFO, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            raw, status = r.read(), r.status
    except urllib.error.HTTPError as e:                            # noqa: PERF203
        raw, status = e.read(), e.code
    except Exception as e:                                         # noqa: BLE001
        return {"status": None, "error": repr(e)[:200], "seconds": round(time.time() - t0, 2), "data": None}
    time.sleep(PAUSE)
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    return {"status": status, "bytes": len(raw), "seconds": round(time.time() - t0 - PAUSE, 2), "data": data}


def span(rows: list, key: str = "time") -> dict:
    ts = [r[key] for r in rows if isinstance(r, dict) and r.get(key) is not None]
    return {"rows": len(rows), "first": clock(min(ts)) if ts else None, "last": clock(max(ts)) if ts else None, "_min": min(ts) if ts else None, "_max": max(ts) if ts else None}


def pub(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def paged(kind: str, user: str, start: int, pages: int) -> dict:
    """Page FORWARD from `start` by the last returned clock + 1 ms: how many rows a walk reaches and where it begins and ends."""
    out, total, t, first = [], 0, start, None
    for _ in range(pages):
        r = post({"type": kind, "user": user, "startTime": t})
        rows = r["data"] if isinstance(r["data"], list) else []
        s = span(rows)
        out.append({"status": r["status"], "seconds": r.get("seconds"), **pub(s)})
        if not rows:
            break
        total += len(rows)
        first = first or s["first"]
        if s["_max"] is None or s["_max"] + 1 <= t:
            break
        t = s["_max"] + 1
    return {"pages": out, "rows_walked": total, "walk_first": first, "walk_last": out[-1]["last"] if out and out[-1]["rows"] else (out[-2]["last"] if len(out) > 1 else None)}


def account(tag: str, user: str) -> dict:
    a: dict = {}
    r = post({"type": "clearinghouseState", "user": user})
    d = r["data"] if isinstance(r["data"], dict) else {}
    a["clearinghouseState"] = {"status": r["status"], "keys": sorted(d), "open_positions": len(d.get("assetPositions", [])), "time": clock(d.get("time")),
                               "position_keys": sorted(d["assetPositions"][0].get("position", {})) if d.get("assetPositions") else None}
    r = post({"type": "portfolio", "user": user})
    win = {}
    for w, s in (r["data"] if isinstance(r["data"], list) else []):
        av = s.get("accountValueHistory", [])
        gaps = sorted(b[0] - a_[0] for a_, b in zip(av, av[1:]))
        win[w] = {"keys": sorted(s), "points": len(av), "first": clock(av[0][0]) if av else None, "last": clock(av[-1][0]) if av else None,
                  "median_step_hours": round(gaps[len(gaps) // 2] / 3.6e6, 2) if gaps else None, "pnl_points": len(s.get("pnlHistory", []))}
    a["portfolio"] = {"status": r["status"], "windows": win}
    r = post({"type": "userFills", "user": user})
    rows = r["data"] if isinstance(r["data"], list) else []
    a["userFills"] = {"status": r["status"], "keys": sorted(rows[0]) if rows else None, **pub(span(rows))}
    a["userFillsByTime_from_2023"] = paged("userFillsByTime", user, OLD, 8)
    a["userFunding_from_2023"] = paged("userFunding", user, OLD, 6)
    r = post({"type": "userFunding", "user": user, "startTime": OLD})
    rows = r["data"] if isinstance(r["data"], list) else []
    stamps = sorted({x["time"] for x in rows})
    a["userFunding_shape"] = {"row_keys": sorted(rows[0]) if rows else None, "delta_keys": sorted(rows[0].get("delta", {})) if rows else None,
                              "distinct_stamps": len(stamps), "coins_in_the_page": len({x.get("delta", {}).get("coin") for x in rows}),
                              "median_step_minutes": round(sorted(b - a_ for a_, b in zip(stamps, stamps[1:]))[len(stamps) // 2] / 6e4, 1) if len(stamps) > 2 else None}
    r = post({"type": "userFunding", "user": user, "startTime": MID})
    a["userFunding_from_2025_06"] = {"status": r["status"], **pub(span(r["data"] if isinstance(r["data"], list) else []))}
    r = post({"type": "userFunding", "user": user, "startTime": MID, "endTime": MID + 30 * 86400 * 1000})
    a["userFunding_2025_06_one_month_window"] = {"status": r["status"], **pub(span(r["data"] if isinstance(r["data"], list) else []))}
    r = post({"type": "historicalOrders", "user": user})
    rows = r["data"] if isinstance(r["data"], list) else []
    a["historicalOrders"] = {"status": r["status"], "keys": sorted(rows[0]) if rows else None, **pub(span(rows, "statusTimestamp"))}
    r = post({"type": "userNonFundingLedgerUpdates", "user": user, "startTime": OLD})
    rows = r["data"] if isinstance(r["data"], list) else []
    kinds: dict = {}
    for x in rows:
        k = x.get("delta", {}).get("type")
        kinds[k] = kinds.get(k, 0) + 1
    a["userNonFundingLedgerUpdates_from_2023"] = {"status": r["status"], "kinds": kinds, **pub(span(rows))}
    r = post({"type": "userRateLimit", "user": user})
    a["userRateLimit_keys"] = sorted(r["data"]) if isinstance(r["data"], dict) else r["status"]
    print(f"\n== {tag}\n" + json.dumps(a, indent=1), flush=True)
    return a


def board() -> dict:
    req = urllib.request.Request(BOARD, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        return {"status": e.code}
    except Exception as e:                                         # noqa: BLE001
        return {"status": None, "error": repr(e)[:200]}
    d = json.loads(raw)
    rows = d.get("leaderboardRows", []) if isinstance(d, dict) else d
    first = rows[0] if rows else {}
    wins = [w[0] for w in first.get("windowPerformances", [])] if isinstance(first, dict) else None
    wkeys = sorted(first["windowPerformances"][0][1]) if wins else None
    return {"status": status, "bytes": len(raw), "seconds": round(time.time() - t0, 1), "top_keys": sorted(d) if isinstance(d, dict) else "list", "rows": len(rows),
            "row_keys": sorted(first) if isinstance(first, dict) else None, "windows": wins, "window_keys": wkeys}


def main() -> None:
    rep: dict = {"probed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "endpoint": INFO, "accounts": {}}
    r = post({"type": "vaultDetails", "vaultAddress": DOCS["docs_vault"]})
    d = r["data"] if isinstance(r["data"], dict) else {}
    rel = d.get("relationship") or {}
    kids = (rel.get("data") or {}).get("childAddresses") or []
    rep["vaultDetails"] = {"status": r["status"], "keys": sorted(d), "followers": len(d.get("followers", [])), "follower_keys": sorted(d["followers"][0]) if d.get("followers") else None,
                           "relationship_type": rel.get("type"), "children": len(kids), "portfolio_windows": [w for w, _ in d.get("portfolio", [])]}
    print("vaultDetails:", json.dumps(rep["vaultDetails"]), flush=True)
    todo = dict(DOCS)
    if kids:
        todo["docs_vault_child"] = kids[0]
    for tag, user in todo.items():
        rep["accounts"][tag] = account(tag, user)
    rep["leaderboard"] = board()
    print("\nleaderboard:", json.dumps(rep["leaderboard"]), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1))
    print("wrote", OUT)




# ---- the second step (same day): what a fetch would cost on ORDINARY accounts, and what the funding rows are.
#   python scripts/ex_hl_account_probe.py second   → output/ex/hl_account_probe2.json
# Five accounts are taken from the public leaderboard at FIXED ranks by account value (written here before the call: 100, 1,000, 5,000,
# 20,000, 40,000); their addresses stay in memory and are neither printed nor written. Per account: the funding rows paged from
# 2024-01-01 to the fold's end (2026-09-15, `endTime`), at most 40 pages — pages, rows, the first and last clock, the stamps' spacing and
# the `nSamples` values; the 14-day PnL points `portfolio` serves. Of the leaderboard itself: counts by account value, no row kept.
RANKS = (100, 1000, 5000, 20000, 40000)
F5_END = int(datetime(2026, 9, 15, tzinfo=timezone.utc).timestamp() * 1000)
Y2024 = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
OUT2 = Path("output/ex/hl_account_probe2.json")


def second() -> None:
    req = urllib.request.Request(BOARD, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        rows = json.loads(r.read())["leaderboardRows"]
    val = sorted((float(x["accountValue"]) for x in rows), reverse=True)
    rep: dict = {"probed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "leaderboard_rows": len(rows),
                 "accounts_by_value_usd": {f">= {k:,}": sum(v >= k for v in val) for k in (10_000_000, 1_000_000, 100_000, 10_000, 1_000)},
                 "smallest_value_listed": round(val[-1], 2), "accounts": {}}
    by_val = sorted(rows, key=lambda x: float(x["accountValue"]), reverse=True)
    print(json.dumps({k: v for k, v in rep.items() if k != "accounts"}), flush=True)
    for rank in RANKS:
        user = by_val[rank - 1]["ethAddress"]
        t, pages, n, first, last, ns, stamps, coins, ended = Y2024, 0, 0, None, None, {}, set(), set(), False
        while pages < 40:
            r = post({"type": "userFunding", "user": user, "startTime": t, "endTime": F5_END})
            d = r["data"] if isinstance(r["data"], list) else []
            pages += 1
            if not d:
                ended = True
                break
            n += len(d)
            for x in d:
                k = str(x.get("delta", {}).get("nSamples"))
                ns[k] = ns.get(k, 0) + 1
                stamps.add(x["time"])
                coins.add(x.get("delta", {}).get("coin"))
            mx = max(x["time"] for x in d)
            first, last = first or clock(min(x["time"] for x in d)), clock(mx)
            if len(d) < 500:
                ended = True
                break
            t = mx + 1
        st = sorted(stamps)
        gaps = sorted(b - a for a, b in zip(st, st[1:]))
        r = post({"type": "portfolio", "user": user})
        win = dict(r["data"]) if isinstance(r["data"], list) else {}
        pa = win.get("perpAllTime", {}).get("pnlHistory", [])
        rep["accounts"][f"rank {rank:,} by value"] = {
            "funding_pages": pages, "funding_rows": n, "walk_reached_the_end": ended, "first": first, "last": last, "distinct_stamps": len(st), "coins": len(coins),
            "stamp_step_hours_median_min": [round(gaps[len(gaps) // 2] / 3.6e6, 1), round(gaps[0] / 3.6e6, 1)] if gaps else None, "nSamples_values": ns,
            "perpAllTime_pnl_points": len(pa), "perpAllTime_first": clock(pa[0][0]) if pa else None,
            "perpAllTime_points_before_2026_09_15": sum(p[0] < F5_END for p in pa)}
        print(f"rank {rank:,}:", json.dumps(rep["accounts"][f"rank {rank:,} by value"]), flush=True)
    OUT2.parent.mkdir(parents=True, exist_ok=True)
    OUT2.write_text(json.dumps(rep, indent=1))
    print("wrote", OUT2)


if __name__ == "__main__":
    sys.exit(second() if sys.argv[1:] == ["second"] else main())
