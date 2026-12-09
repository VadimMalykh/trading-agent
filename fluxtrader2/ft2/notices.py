"""P8, decision DN1 — the exchange's own WARNING NOTICES on a name whose perpetual already trades, as a per-name event: the source audit.
`ft2 notices events|bars|funding|audit`. Label-free: titles, release times, the archive's bar COUNTS, the traded volume BEFORE t0 and the
cost rows — no price of any name is read here (the slice is opened for `symbol`, `open_time` and, in `activity`, `volume`).

kinds      `tag`          the Monitoring Tag EXTENDED to the token — the names a title lists after "Extend the Monitoring Tag to [Include]",
                          up to its "Remove …" clause or its date (a removal of a tag and every Seed Tag line are NOT events here);
           `spot_delist`  the token's spot delisting ("Binance Will Delist A, B on <date>", `events.parse_title`'s kind);
           `perp_delist`  the perpetual's own delisting (`events.parse_title`'s kind; the contract is the base as written + USDT).
t0         the article's `releaseDate` (UTC, to the millisecond) — the notice is the event and is public at t0: t0 = ts_known = release.
contract   a token's perpetual is `upgrades.contract_for` (the plain name over a 1000× one), and it must be LISTED in the release's month by
           `um_first_month.csv` (first month ≤ the release's ≤ last month) — a token with no live USDT perpetual is not a candidate.
eligible   the perpetual ≥ 30 days old at t0 (`upgrades.perp_first`; a younger one is a launch, R28's population); one cell a name per 7
           days over ALL kinds (a later notice on the name inside 7 days of its previous kept one is a follow-up); t0 in F1 … F5.
lists      `ft2/notices_f14.csv` (t0 in F1 … F4) and `ft2/notices_f5.csv` (t0 in F5), written by `events` under output/notices/ and frozen
           by hand (copied beside this file, committed) BEFORE a registration is written. They hold no price.
bars       per frozen row the 5m bars the slice holds on [t0 − 2 d (floored to the hour), t0 + 4 d) and on the two holds' spans
           ([t0, t0 + 1 d + 15 min) and [t0, t0 + 3 d + 15 min)). The archive keeps FLAT bars after a contract is settled (measured
           2026-12-08: a delisted contract's bars run months past its notice), so a bar count cannot see a settlement: a perpetual's
           delisting has a cell at a hold only where its title carries the settlement's date and the hold's exit is before that day
           begins; a tag or a spot delisting whose contract is settled inside the hold is COUNTED (`settles_3d`), not dropped.
           `--fetch`: the missing (name, month) files of the lists in `--tags` from the archive, the slice re-ingested whole under
           `krlist`'s fingerprint (R28's route).
funding    (decision DO, 2026-12-09) per frozen row the funding SETTLEMENTS `funding_archive` holds between the entry and each hold's exit
           (stamps only): a name without a row pays zero funding silently in the harness — R113's defect on 13 cells. `--fetch`: the
           monthly `fundingRate` files of the rows' windows for the lists in `--tags`, every settlement the table lacks added (a hole
           inside a name's old extent too), every old row kept to the digit, nothing stamped at or after F5's end.
audit      the counts a registration needs before its thresholds are written: by kind × fold, the notices (release instants) behind them,
           members, the twelve, the hour, the bars, the cells by hold, the cost rows → output/notices/audit.md / .json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import coinbase as cb
from . import data, folds
from . import events as bn_events
from . import upgrades as up
from .krw import TWELVE

OUT = Path("output/notices")
LISTS = {"f14": Path(__file__).with_name("notices_f14.csv"), "f5": Path(__file__).with_name("notices_f5.csv")}
TAGS = {"F1": "f14", "F2": "f14", "F3": "f14", "F4": "f14", "F5": "f5"}
KINDS = ("tag", "spot_delist", "perp_delist")
PERP_AGE, COLLAPSE = up.PERP_AGE, up.COLLAPSE
BAR, DAY = up.BAR, up.DAY
WINDOW = (pd.Timedelta(days=-2), pd.Timedelta(days=4))
HOLDS = {"1d": pd.Timedelta(days=1), "3d": pd.Timedelta(days=3)}
SLACK = BAR * 3                                    # the decision bar, the entry a bar later, the exit bar
MIN_SHARE = 0.95
TAG_RE = re.compile(r"Extend the Monitoring Tag to (?:Include )?(.+?)(?:,? and Remove |, Remove | on \d{4}-\d{2}-\d{2}|$)")
LIST_COLS = ["symbol", "base", "mult", "kind", "t0", "ts_known", "release", "id", "code", "fold", "block", "perp_first", "perp_first_source",
             "perp_age_days", "member_at_t0", "twelve", "n_in_notice", "prior_tag", "effective", "title"]
FILES = {"F1+F2": "MEMBERS_CSV", "F3+F4": "F34_MEMBERS_CSV", "F5": "F5_MEMBERS_CSV"}


def tag_names(title: str) -> list[str]:
    """The tokens a title EXTENDS the Monitoring Tag to; [] for a title that extends it to none (a removal, the tags' introduction)."""
    m = TAG_RE.search(title)
    if not m:
        return []
    return list(dict.fromkeys(t for t in (x.strip() for x in re.split(r",|&| and ", m.group(1))) if re.fullmatch(r"[A-Z0-9]{1,10}", t) and not t.isdigit()))


def member_symbols() -> pd.DataFrame:
    """(block, block_end, symbol) of the screener's point-in-time members on F1 … F5; an indirection the tests replace."""
    from . import universe
    parts = []
    for name in FILES.values():
        f = getattr(universe, name)
        if Path(f).exists():
            m = pd.read_csv(f, usecols=["block", "symbol"])
            m["block"] = pd.to_datetime(m["block"], utc=True)
            starts = sorted(m["block"].unique())
            nxt = dict(zip(starts, starts[1:]))
            m["block_end"] = m["block"].map(lambda a: nxt.get(a, a + pd.Timedelta(days=30)))
            parts.append(m)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["block", "symbol", "block_end"])


def announcements() -> pd.DataFrame:
    """`binance_events.parquet`; an indirection the tests replace."""
    return pd.read_parquet(bn_events.BINANCE)


def candidates(bn: pd.DataFrame) -> pd.DataFrame:
    """One row a (notice, name): kind, tick (the token, or the contract's base as written for a perpetual's delisting), release, id, code,
    title, effective, n_in_notice."""
    art = bn.drop_duplicates("id")
    rows = []
    for r in art.itertuples(index=False):
        for t in tag_names(r.title):
            rows.append({"kind": "tag", "tick": t, "release": r.release, "id": int(r.id), "code": r.code, "title": r.title, "effective": r.effective})
    for k in ("spot_delist", "perp_delist"):
        for r in bn[(bn["kind"] == k) & (bn["symbol"] != "")].itertuples(index=False):
            rows.append({"kind": k, "tick": r.symbol, "release": r.release, "id": int(r.id), "code": r.code, "title": r.title, "effective": r.effective})
    C = pd.DataFrame(rows, columns=["kind", "tick", "release", "id", "code", "title", "effective"]).drop_duplicates(["kind", "id", "tick"])
    C["n_in_notice"] = C.groupby(["kind", "id"])["tick"].transform("size")
    return C


def _live(fm: pd.DataFrame, symbol: str, t: pd.Timestamp) -> bool:
    c = fm[fm["symbol"] == symbol]
    pm = pd.Period(t.tz_convert("UTC").tz_localize(None), freq="M")
    return bool(len(c)) and bool((c["fm"].iloc[0] <= pm) and (c["lm"].iloc[0] >= pm))


def events(write: bool = True) -> pd.DataFrame:
    """Every candidate with its contract, its flags and `why`; the eligible ones written as the lists to freeze."""
    C = candidates(announcements())
    fm = up.contracts()
    known = set(fm["symbol"])
    C["symbol"] = [(t + "USDT" if t + "USDT" in known else None) if k == "perp_delist" else up.contract_for(fm, t, r) for k, t, r in zip(C["kind"], C["tick"], C["release"])]
    C["live"] = [bool(s) and _live(fm, s, r) for s, r in zip(C["symbol"], C["release"])]
    pf = up.perp_first(sorted(set(C["symbol"].dropna())), fm).set_index("symbol")
    M = member_symbols()
    C["base"] = C["symbol"].map(lambda s: cb.base(s) if s else None)
    C["mult"] = C["symbol"].map(lambda s: cb.mult_of(s) if s else np.nan)
    C["perp_first"] = C["symbol"].map(pf["perp_first"]) if len(pf) else pd.NaT
    C["perp_first_source"] = C["symbol"].map(pf["perp_first_source"]) if len(pf) else "none"
    C["t0"] = C["ts_known"] = C["release"]
    C["perp_age_days"] = (C["t0"] - C["perp_first"]).dt.days
    C["fold"] = C["t0"].map(up.fold_of)
    C["block"] = [up.block_at(M, t) for t in C["t0"]]
    C["member_at_t0"] = [bool(s) and up.member_at(M, s, t) for s, t in zip(C["symbol"], C["t0"])]
    C["twelve"] = C["symbol"].isin(TWELVE)
    C["korder"] = C["kind"].map({k: i for i, k in enumerate(KINDS)})
    C = C.sort_values(["t0", "korder", "tick"]).reset_index(drop=True)
    why, last_kept, tagged = [], {}, set()
    for r in C.itertuples():
        prior = r.symbol in tagged
        if not r.symbol:
            w = "no USDT perpetual of the name in the archive"
        elif not r.live:
            w = "no perpetual of the name listed in the release's month"
        elif r.symbol in last_kept and r.t0 - last_kept[r.symbol] < COLLAPSE:
            w = f"a follow-up within {COLLAPSE.days} days of the name's previous notice"
        elif r.perp_first_source == "none" or pd.isna(r.perp_age_days):
            w = "no perpetual first bar known"
        elif r.perp_age_days < PERP_AGE.days:
            w = f"the perpetual younger than {PERP_AGE.days} days at t0 (a launch, R28's population)"
        elif r.fold not in TAGS:
            w = "outside F1 … F5"
        else:
            w = "eligible"
        if w == "eligible" or w.startswith("outside") or w.startswith("the perpetual younger"):
            last_kept[r.symbol] = r.t0
        if r.symbol and r.kind == "tag":
            tagged.add(r.symbol)
        why.append((w, prior))
    C["why"], C["prior_tag"] = [w for w, _ in why], [p for _, p in why]
    E = C[[*LIST_COLS, "tick", "why"]]
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        E.to_csv(OUT / "events.csv", index=False)
        el = E[E["why"] == "eligible"]
        for tag in LISTS:
            el[el["fold"].map(TAGS) == tag][LIST_COLS].to_csv(OUT / f"notices_{tag}.csv", index=False)
        print(summary(E))
    return E


def summary(E: pd.DataFrame) -> str:
    el = E[E["why"] == "eligible"]
    t = el.groupby(["kind", "fold"]).size().unstack(fill_value=0) if len(el) else pd.DataFrame()
    return "\n".join([f"notices: {len(E)} candidates ({E['id'].nunique()} articles) → {len(el)} eligible on {el['symbol'].nunique()} names", t.to_string(), "",
                      E[E["why"] != "eligible"].groupby(["kind", "why"]).size().to_string()])


def frozen(tags=("f14", "f5")) -> pd.DataFrame:
    parts = []
    for tag in tags:
        p = LISTS[tag]
        if p.exists():
            d = pd.read_csv(p)
            for c in ("t0", "ts_known", "release", "block", "perp_first", "effective"):
                d[c] = pd.to_datetime(d[c], utc=True, format="ISO8601")
            parts.append(d.assign(list=tag))
    if not parts:
        raise SystemExit(f"notices: no frozen list at {[str(p) for p in LISTS.values()]} — run `ft2 notices events`, freeze the lists, commit")
    return pd.concat(parts, ignore_index=True)


# ---- the bars (counts) --------------------------------------------------------------------------------------------------------
def coverage(L: pd.DataFrame) -> pd.DataFrame:
    """Per row: the bars held in the window and in each hold's span (counts of `open_time`; no price)."""
    from . import archive
    syms = sorted(set(L["symbol"]))
    have = pd.DataFrame(columns=["symbol", "open_time"])
    if (data.PROC / f"{up.SLICE}.parquet").exists() or (data.PROC / up.SLICE).is_dir():
        have = data.load(up.SLICE, columns=["symbol", "open_time"], symbols=syms)
        have["open_time"] = up._utc(have["open_time"])
    by = {str(s): np.sort(g["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")) for s, g in have.groupby("symbol", observed=True)}
    n64 = lambda t: np.datetime64(t.tz_convert("UTC").tz_localize(None), "ns")   # noqa: E731

    def count(t, a, b):
        return int(np.searchsorted(t, n64(b)) - np.searchsorted(t, n64(a)))

    out = []
    for r in L.itertuples(index=False):
        t = by.get(r.symbol, np.array([], dtype="datetime64[ns]"))
        a, b = (r.t0 + WINDOW[0]).floor("h"), r.t0 + WINDOW[1]
        row = {"symbol": r.symbol, "t0": r.t0, "kind": r.kind, "fold": r.fold, "bars": count(t, a, b), "expected": int((b - a) / BAR),
               "months": archive.months_between(a.date(), (b - BAR).date())}
        row["share"] = row["bars"] / row["expected"]
        row["before"] = count(t, a, r.t0.floor("5min")) / int((r.t0.floor("5min") - a) / BAR)
        for h, d in HOLDS.items():
            a1, b1 = r.t0.floor("5min"), r.t0.floor("5min") + d + SLACK
            row[f"alive_{h}"] = count(t, a1, b1) / int((b1 - a1) / BAR)
        out.append(row)
    return pd.DataFrame(out)


def bars(fetch: bool = False, fetch_tags: tuple[str, ...] = ("f14",)) -> dict:
    """The frozen rows' bars counted; with `fetch` the (name, month) files missing for the rows of `fetch_tags` come from the archive's
    monthly 5m klines and the slice is re-ingested whole under krlist's fingerprint (every name it held comes back row for row, or void).
    A contract that stopped trading inside its window stays short after the fetch: that is the contract, not the archive."""
    from . import archive, krlist
    L = frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    cov = coverage(L)
    cov["list"] = L["list"].to_numpy()
    need = krlist.missing_months(cov[cov["list"].isin(fetch_tags)], MIN_SHARE)
    rep = {"rows": int(len(cov)), "complete": int((cov["share"] >= MIN_SHARE).sum()),
           "by_list": {str(k): {"rows": int(len(g)), "complete": int((g["share"] >= MIN_SHARE).sum())} for k, g in cov.groupby("list")},
           "missing_files_in_fetch_tags": int(sum(len(m) for m in need.values())), "missing_symbols_in_fetch_tags": len(need)}
    if fetch and need:
        fp = krlist.fingerprint()
        fp.to_csv(OUT / "fingerprint_before.csv", index=False)
        rep["fetch"] = {sym: archive.fetch_monthly("klines", sym, sub="5m", months=months) for sym, months in need.items()}
        rep["ingest"] = {k: str(v) for k, v in data.ingest_klines(krlist.ingest_symbols(sorted(need))).items()}
        chk = krlist.fingerprint_check(fp)
        (OUT / "fingerprint_check.json").write_text(json.dumps(chk, indent=1, default=str))
        rep["fingerprint"] = {"pass": chk["pass"], "changed": chk["changed"][:10], "names_before": chk["names_before"], "names_after": chk["names_after"]}
        if not chk["pass"]:
            print(json.dumps(rep, indent=1, default=str))
            raise SystemExit(2)
        cov = coverage(L)
        cov["list"] = L["list"].to_numpy()
        rep["complete_after"] = int((cov["share"] >= MIN_SHARE).sum())
        rep["by_list_after"] = {str(k): int((g["share"] >= MIN_SHARE).sum()) for k, g in cov.groupby("list")}
    cov.drop(columns=["months"]).to_csv(OUT / "bars.csv", index=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "fetch"}, indent=1, default=str))
    return rep


# ---- the activity before t0 (2026-12-09: is the contract alive at its notice? volume before t0 only — no price, nothing after t0) -------
LIVE_BARS, LIVE_MIN = 288, 144                     # the 24 hours before t0; a row is LIVE when at least half of those 5m bars traded


def activity(L: pd.DataFrame) -> pd.DataFrame:
    """Per frozen row: of the 288 5m bars that closed at or before t0, how many the slice holds and how many TRADED (volume > 0). The
    archive keeps FLAT, volume-less bars — and sometimes funding rows at the default rate — long after a contract is settled, and
    `um_first_month`'s last month counts those files, so a frozen row can sit on a contract that was dead at its notice (found
    2026-12-09: seven of R113's 72 cells). Volume BEFORE t0 only."""
    syms = sorted(set(L["symbol"]))
    cols = ["symbol", "open_time", "volume"]
    have = pd.DataFrame(columns=cols)
    if (data.PROC / f"{up.SLICE}.parquet").exists() or (data.PROC / up.SLICE).is_dir():
        have = data.load(up.SLICE, columns=cols, symbols=syms)
        have["open_time"] = up._utc(have["open_time"])
    by = {}
    for sym, g in have.groupby("symbol", observed=True):
        g = g.sort_values("open_time")
        by[str(sym)] = (g["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]"), np.concatenate([[0], np.cumsum(g["volume"].to_numpy() > 0)]))
    out = []
    for r in L.itertuples(index=False):
        t, cum = by.get(r.symbol, (np.array([], dtype="datetime64[ns]"), np.array([0])))
        b = np.datetime64(r.t0.floor("5min").tz_convert("UTC").tz_localize(None), "ns")          # a bar opened before floor(t0) has closed at or before t0
        i0, i1 = np.searchsorted(t, b - np.timedelta64(LIVE_BARS * 5, "m")), np.searchsorted(t, b)
        out.append({"symbol": r.symbol, "t0": r.t0, "kind": r.kind, "fold": r.fold, "list": r.list, "bars_24h_before": int(i1 - i0), "traded_24h_before": int(cum[i1] - cum[i0])})
    A = pd.DataFrame(out)
    A["live"] = A["traded_24h_before"] >= LIVE_MIN
    return A


# ---- the funding (decision DO: stamps counted, files fetched; no rate and no price read) -----------------------------------------------
FUND_MIN, FUND_GAP_H = 9, 8.0 + 1 / 60             # a 3-day hold's settlements at one every 8 hours; the longest stretch allowed without one
FUND_END = folds.bounds("F5", embargoed=False)[1]   # nothing stamped at or after F5's end comes into the table here (F6's days: R108's clause)


def funding_cover(L: pd.DataFrame, stamps: dict) -> pd.DataFrame:
    """Per frozen row: the settlements of the name in `stamps` (name → sorted ns) with entry < stamp ≤ exit at each hold — the entry is one
    bar after the first 5m bar closing strictly after t0, as a registration's — and the longest stretch of the 3-day hold without one."""
    out = []
    for r in L.itertuples(index=False):
        s = stamps.get(r.symbol, np.array([], dtype="int64"))
        a = (r.t0.floor("5min") + 2 * BAR).value
        row = {"symbol": r.symbol, "t0": r.t0, "kind": r.kind, "fold": r.fold, "list": r.list}
        for h, d in HOLDS.items():
            b = a + d.value
            w = s[(s > a) & (s <= b)]
            row[f"n_{h}"] = int(len(w))
            row[f"gap_h_{h}"] = float(np.diff(np.concatenate([[a], w, [b]])).max() / 3.6e12)
        row["ok_3d"] = bool(row["n_3d"] >= FUND_MIN and row["gap_h_3d"] <= FUND_GAP_H)
        out.append(row)
    return pd.DataFrame(out)


def _stamps(f: pd.DataFrame, names) -> dict:
    f = f[f["symbol"].isin(set(names))]
    return {str(s): np.sort(pd.DatetimeIndex(g).as_unit("ns").asi8) for s, g in f.groupby("symbol")["ts"]}


def funding(fetch: bool = False, fetch_tags: tuple[str, ...] = ("f14",)) -> dict:
    """The frozen rows' funding settlements counted (stamps only); with `fetch` the monthly `fundingRate` files of every window
    [t0 − 2 d, t0 + 4 d) of the rows of `fetch_tags` come from the archive and every settlement of those names that `funding_archive`
    does not hold comes in — a hole inside a name's old extent too (next60data's rule) — except stamps at or after F5's end. Every old
    row is kept to the digit, or nothing is written (exit 2)."""
    from . import archive
    L = frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    path = data.PROC / "funding_archive.parquet"
    old = pd.read_parquet(path)
    old["symbol"] = old["symbol"].astype(str)
    old["ts"] = pd.to_datetime(old["ts"], utc=True)
    names = sorted(set(L["symbol"]))
    before = funding_cover(L, _stamps(old, names))
    tab = lambda c: {f"{k[0]} {k[1]}": f"{int(g['ok_3d'].sum())} of {len(g)}" for k, g in c.groupby(["list", "kind"])}   # noqa: E731
    rep = {"rows": int(len(L)), "table_rows_before": int(len(old)), "table_names_before": int(old["symbol"].nunique()), "ok_3d_before": tab(before), "fetch_tags": list(fetch_tags) if fetch else []}
    out = old
    if fetch:
        need: dict[str, set] = {}
        for r in L[L["list"].isin(fetch_tags)].itertuples(index=False):
            a, b = (r.t0 + WINDOW[0]).floor("h"), r.t0 + WINDOW[1]
            need.setdefault(r.symbol, set()).update(archive.months_between(a.date(), (b - BAR).date()))
        fetched = {s: archive.fetch_monthly("fundingRate", s, months=sorted(m)) for s, m in sorted(need.items())}
        rep["fetch_totals"] = {k: int(sum(v[k] for v in fetched.values())) for k in ("ok", "skip", "bad", "err", "missing")}
        rep["fetch_missing_by_name"] = {s: v["missing"] for s, v in fetched.items() if v["missing"]}
        have = {s: set(pd.DatetimeIndex(g).asi8) for s, g in old[old["symbol"].isin(need)].groupby("symbol")["ts"]}
        parts, added, cut = [], {}, 0
        for sym in sorted(need):
            df = data._read_zips("fundingRate", sym)
            if df.empty:
                added[sym] = 0
                continue
            new = pd.DataFrame({"symbol": sym, "ts": pd.to_datetime(df["calc_time"], unit="ms", utc=True).dt.round("s"), "rate": df["last_funding_rate"].astype(float),
                                "interval_h": df["funding_interval_hours"].astype("int16")})
            new = new.sort_values("ts", kind="mergesort").drop_duplicates(["symbol", "ts"], keep="last")
            new = new[~np.isin(pd.DatetimeIndex(new["ts"]).asi8, np.fromiter(have.get(sym, ()), dtype="int64"))]
            cut += int((new["ts"] >= FUND_END).sum())
            new = new[new["ts"] < FUND_END]
            added[sym] = int(len(new))
            if len(new):
                parts.append(new)
        out = pd.concat([old, *parts], ignore_index=True).sort_values(["symbol", "ts"], kind="mergesort").reset_index(drop=True)
        assert not out.duplicated(["symbol", "ts"]).any()
        chk = old.merge(out, on=["symbol", "ts"], how="left", suffixes=("_o", "_n"))
        same = bool(len(chk) == len(old) and chk["rate_n"].notna().all() and np.array_equal(chk["rate_o"].to_numpy(), chk["rate_n"].to_numpy())
                    and (chk["interval_h_o"].to_numpy() == chk["interval_h_n"].to_numpy()).all())
        rep.update({"names_fetched": len(need), "rows_added": int(sum(added.values())), "names_gaining_rows": int(sum(v > 0 for v in added.values())),
                    "stamps_at_or_after_F5s_end_left_out": cut, "table_rows_after": int(len(out)), "table_names_after": int(out["symbol"].nunique()), "old_rows_identical": same})
        if not same or rep["fetch_totals"]["err"] or rep["fetch_totals"]["bad"]:
            (OUT / "funding.json").write_text(json.dumps(rep, indent=1, default=str))
            print(json.dumps(rep, indent=1, default=str))
            raise SystemExit(2)
        out = out.assign(symbol=out["symbol"].astype("category"))
        out.to_parquet(path, index=False)
        out["symbol"] = out["symbol"].astype(str)
    cov = funding_cover(L, _stamps(out, names))
    cov.to_csv(OUT / "funding.csv", index=False)
    rep["ok_3d"] = tab(cov)
    rep["short"] = [f"{r.symbol} {r.t0:%Y-%m-%d} {r.kind} ({r.list}) n {r.n_3d} gap {r.gap_h_3d:.1f}h" for r in cov[~cov["ok_3d"]].itertuples()]
    (OUT / "funding.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return rep


# ---- the audit (counts and costs; no price of an event's name) -----------------------------------------------------------------
def cells(L: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Per row and hold: the hold's exit inside its list's market (F1 … F4 ends at F4's end, F5 at F5's), the bars before t0 and the hold's
    own span complete — the cells a registration can read, counted BEFORE any threshold is written."""
    ends = {"f14": folds.bounds("F4", embargoed=False)[1], "f5": folds.bounds("F5", embargoed=False)[1]}
    c = cov.set_index(["symbol", "t0", "kind"])
    c = c[~c.index.duplicated()]
    out = L[["symbol", "t0", "kind", "fold", "list", "id", "member_at_t0", "twelve"]].copy()
    key = list(zip(L["symbol"], L["t0"], L["kind"]))
    out["before"] = [float(c["before"].get(k, 0.0)) >= MIN_SHARE for k in key]
    perp = L["kind"] == "perp_delist"
    for h, d in HOLDS.items():
        inside = L["t0"] + d + SLACK < L["list"].map(ends)
        alive = pd.Series([float(c[f"alive_{h}"].get(k, 0.0)) >= MIN_SHARE for k in key], index=L.index)
        unsettled = ~perp | (L["effective"].notna() & (L["t0"] + d + SLACK < L["effective"]))      # NaT compares False: no date, no cell
        out[f"cell_{h}"] = (inside & alive & unsettled & out["before"]).to_numpy()
    return out


def settles_inside(L: pd.DataFrame, E: pd.DataFrame, hold: pd.Timedelta) -> pd.Series:
    """Per row: a perpetual's delisting of the same contract (any candidate, a follow-up too) is dated before the hold's exit day ends."""
    p = E[(E["kind"] == "perp_delist") & E["effective"].notna()]
    by = {s: g["effective"].to_numpy() for s, g in p.groupby("symbol")}
    out = []
    for r in L.itertuples(index=False):
        e = pd.DatetimeIndex(by.get(r.symbol, []))
        out.append(bool(len(e)) and bool(((e >= r.t0.floor("D")) & (e <= (r.t0 + hold + SLACK).floor("D"))).any()))
    return pd.Series(out, index=L.index)


def cost_within(L: pd.DataFrame, days: int = 7) -> pd.Series:
    """Per row: `cost_daily_wide` holds a row of the name on t0's day or within `days` before (a count; the bar's fallback rule)."""
    from .cost import DAILY_WIDE
    if not Path(DAILY_WIDE).exists():
        return pd.Series(False, index=L.index)
    w = pd.read_parquet(DAILY_WIDE, columns=["symbol", "day"])
    w["day"] = up._utc(w["day"]).dt.floor("D")
    by = {str(s): np.sort(g["day"].dt.tz_localize(None).to_numpy().astype("datetime64[ns]")) for s, g in w.groupby("symbol", observed=True)}
    out = []
    for r in L.itertuples(index=False):
        t, d0 = by.get(r.symbol, np.array([], dtype="datetime64[ns]")), np.datetime64(r.t0.floor("D").tz_localize(None), "ns")
        out.append(bool(np.searchsorted(t, d0, side="right") - np.searchsorted(t, d0 - np.timedelta64(days, "D")) > 0))
    return pd.Series(out, index=L.index)


def audit(today: pd.Timestamp | None = None) -> str:
    today = today or pd.Timestamp.now("UTC")
    L = frozen()
    cov = coverage(L)
    cr = up.cost_rows(L)
    X = cells(L, cov)
    OUT.mkdir(parents=True, exist_ok=True)
    X.to_csv(OUT / "cells.csv", index=False)
    E = pd.read_csv(OUT / "events.csv") if (OUT / "events.csv").exists() else None
    if E is not None:
        E["effective"] = pd.to_datetime(E["effective"], utc=True, format="ISO8601")
        X["settles_3d"] = settles_inside(L, E, HOLDS["3d"]).to_numpy()
    X["cost_7d"] = cost_within(L).to_numpy()
    act = activity(L)
    act.to_csv(OUT / "activity.csv", index=False)
    X["traded_24h_before"], X["live"] = act["traded_24h_before"].to_numpy(), act["live"].to_numpy()
    try:                                                              # the settlements in each row's 3-day hold (stamps only; decision DO)
        fa = pd.read_parquet(data.PROC / "funding_archive.parquet", columns=["symbol", "ts"])
        fa["symbol"], fa["ts"] = fa["symbol"].astype(str), pd.to_datetime(fa["ts"], utc=True)
        X["fund_3d"] = funding_cover(L, _stamps(fa, set(L["symbol"])))["ok_3d"].to_numpy()
    except FileNotFoundError:
        X["fund_3d"] = False
    X.to_csv(OUT / "cells.csv", index=False)
    tab = lambda g, col: g.groupby(["kind", col]).size().unstack(fill_value=0)   # noqa: E731
    by_kf = tab(L, "fold")
    notices_kf = L.drop_duplicates(["kind", "id"]).groupby(["kind", "fold"]).size().unstack(fill_value=0)
    instants = L.groupby("list").agg(rows=("t0", "size"), instants=("t0", "nunique"), days=("t0", lambda s: s.dt.floor("D").nunique()),
                                     weeks=("t0", lambda s: s.dt.tz_localize(None).dt.to_period("W").nunique()), names=("symbol", "nunique"))
    cell_tab = {h: X[X[f"cell_{h}"]].groupby(["kind", "list"]).size().unstack(fill_value=0) for h in HOLDS}
    cell_inst = {h: X[X[f"cell_{h}"]].groupby(["kind", "list"])["t0"].nunique().unstack(fill_value=0) for h in HOLDS}
    eff = ((L["effective"] - L["t0"]) / DAY)[L["kind"] == "perp_delist"].dropna()
    hod = pd.DatetimeIndex(L["t0"]).hour.value_counts().sort_index()
    rt = cr["rt_day0"].astype(float) if len(cr) else pd.Series(dtype=float)
    q = lambda s: s.quantile([0.1, 0.5, 0.9]).round(1).tolist() if len(s) else None   # noqa: E731
    J = {"generated": f"{today:%Y-%m-%d %H:%M} UTC", "rows": int(len(L)), "names": int(L["symbol"].nunique()),
         "by_kind_fold": {str(k): {str(c): int(v) for c, v in r.items()} for k, r in by_kf.iterrows()},
         "notices_by_kind_fold": {str(k): {str(c): int(v) for c, v in r.items()} for k, r in notices_kf.iterrows()},
         "by_list": {str(k): {c: int(v) for c, v in r.items()} for k, r in instants.iterrows()},
         "members_at_t0": {str(k): int(v) for k, v in L.groupby("list")["member_at_t0"].sum().items()},
         "twelve": sorted(f"{s} {t:%Y-%m-%d} {k}" for s, t, k in zip(L[L["twelve"]]["symbol"], L[L["twelve"]]["t0"], L[L["twelve"]]["kind"])),
         "prior_tag_by_kind": {str(k): int(v) for k, v in L.groupby("kind")["prior_tag"].sum().items()},
         "perp_age_days_q10_50_90": q(L["perp_age_days"]), "t0_hour_utc": {int(k): int(v) for k, v in hod.items()},
         "bars_window_complete": {str(k): f"{int((g['share'] >= MIN_SHARE).sum())} of {len(g)}" for k, g in cov.assign(list=L["list"].to_numpy()).groupby("list")},
         "bars_before_complete": int(X["before"].sum()),
         "cells": {h: {str(k): {str(c): int(v) for c, v in r.items()} for k, r in t.iterrows()} for h, t in cell_tab.items()},
         "cell_instants": {h: {str(k): {str(c): int(v) for c, v in r.items()} for k, r in t.iterrows()} for h, t in cell_inst.items()},
         "perp_delist_effective_minus_t0_days_q10_50_90": q(eff), "perp_delist_rows_with_a_date": int(len(eff)),
         "gate_kinds": {str(k): {"cells_1d": int(g["cell_1d"].sum()), "cells_3d": int(g["cell_3d"].sum()), "settles_3d": int(g.get("settles_3d", pd.Series(False, index=g.index))[g["cell_3d"]].sum()),
                                 "cost_7d": int(g["cost_7d"][g["cell_1d"]].sum()),
                                 "funding_3d": int(g["fund_3d"][g["cell_3d"]].sum()), "cost_7d_of_cells_3d": int(g["cost_7d"][g["cell_3d"]].sum()),
                                 "live_of_cells_3d": int(g["live"][g["cell_3d"]].sum()), "live_with_funding_of_cells_3d": int((g["live"] & g["fund_3d"])[g["cell_3d"]].sum()),
                                 "live_with_funding_and_cost_of_cells_3d": int((g["live"] & g["fund_3d"] & g["cost_7d"])[g["cell_3d"]].sum()),
                                 "notices_of_live_with_funding_cells_3d": int(g["id"][g["cell_3d"] & g["live"] & g["fund_3d"]].nunique())} for k, g in X.groupby(["list", "kind"])},
         "taker_rt_day0_bps_q10_50_90": q(rt.dropna()), "taker_rt_missing_day0": int(rt.isna().sum()) if len(rt) else int(len(L)),
         "taker_rt_day0_by_kind_median": {str(k): round(float(v), 1) for k, v in cr.assign(kind=L["kind"].to_numpy()).groupby("kind")["rt_day0"].median().items()} if len(cr) else {},
         "live_rule": f"at least {LIVE_MIN} of the {LIVE_BARS} 5m bars that closed at or before t0 traded (volume > 0)",
         "traded_24h_before_distribution": {str(k): int(v) for k, v in pd.cut(X["traded_24h_before"], [-1, 0, 71, 143, 215, 287, 288]).value_counts().sort_index().items()},
         "dead_rows": [f"{r.symbol} {r.t0:%Y-%m-%d} {r.kind} ({r.list}) traded {r.traded_24h_before}" for r in X[~X["live"]].itertuples()],
         "candidates": None if E is None else {"n": int(len(E)), "why": E["why"].value_counts().to_dict()},
         "known_at": "t0 = the article's releaseDate (the notice IS the event); a registration's decision bar is the first 5m bar closing strictly after t0; nothing here reads a price"}
    (OUT / "audit.json").write_text(json.dumps(J, indent=1, default=str))
    md = ["# notices — the exchange's warning notices on a name whose perpetual trades (decision DN1)", f"generated {J['generated']} · the frozen lists {', '.join(p.name for p in LISTS.values())}", "",
          f"**{len(L)} eligible rows** on {J['names']} names (a live perpetual ≥ {PERP_AGE.days} d old at the release; one a name per {COLLAPSE.days} days over all kinds; t0 in F1 … F5)", "",
          "## Rows by kind × fold", by_kf.to_string(), "", "## The notices (articles) behind them, by kind × fold", notices_kf.to_string(), "",
          "## By list: rows, distinct release instants, days, weeks, names", instants.to_string(), "",
          f"members at t0 by list {json.dumps(J['members_at_t0'])}; the twelve's rows {J['twelve']}; rows on a name tagged before, by kind {json.dumps(J['prior_tag_by_kind'])}", "",
          "## The hour of t0 (UTC)", hod.to_string(), "",
          "## Bars", f"the window [t0 − 2 d, t0 + 4 d) complete (≥ 95 %): {json.dumps(J['bars_window_complete'])}; the two days before t0 complete on {J['bars_before_complete']} of {len(L)}", "",
          *[x for h in HOLDS for x in (f"## Cells at {h} (the exit inside the list's market, the bars before t0 and the hold's span ≥ 95 %) — rows, then distinct instants", cell_tab[h].to_string(), cell_inst[h].to_string(), "")],
          "## The settlement (a perpetual's delisting: the title's date − t0, days) and, per list × kind, the cells, those settled inside 3 d, those with a cost row within 7 d, those of the 3-day cells whose hold holds its funding settlements (≥ 9, no stretch over 8 h without one)",
          f"q10/50/90 {J['perp_delist_effective_minus_t0_days_q10_50_90']} on {len(eff)} rows with a date", json.dumps(J["gate_kinds"]), "",
          f"## Alive at the notice? — {J['live_rule']}; the bars that traded in the 24 h before t0, rows by bucket", json.dumps(J["traded_24h_before_distribution"]),
          f"dead rows ({len(J['dead_rows'])}): " + "; ".join(J["dead_rows"]), "",
          "## The cost rows — `costwide`'s taker round trip on t0's day (bps)", f"q10/50/90 {J['taker_rt_day0_bps_q10_50_90']}; by kind (median) {json.dumps(J['taker_rt_day0_by_kind_median'])}; missing on the day: {J['taker_rt_missing_day0']}", "",
          "## Candidates not eligible", "" if E is None else E[E["why"] != "eligible"].groupby(["kind", "why"]).size().to_string(), "", "## Known-at", J["known_at"]]
    (OUT / "audit.md").write_text("\n".join(md))
    return "\n".join(md)


def main(action: str, fetch: bool = False, tags: tuple[str, ...] = ("f14",)) -> None:
    if action == "events":
        events()
    elif action == "bars":
        bars(fetch=fetch, fetch_tags=tags)
    elif action == "funding":
        funding(fetch=fetch, fetch_tags=tags)
    elif action == "audit":
        print(audit())
    else:
        sys.exit(f"notices: unknown action {action}")
