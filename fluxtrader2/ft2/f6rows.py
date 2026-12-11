"""The DESCRIBED rows of R91's session on F6 (docs/PLAN.md §8: R91 (a)–(g), R93, R98 (a)–(c), R99 (a)–(g), and decision DA2's capacity
column under each) — `ft2 f6 rows91 | rows93 | rows98 | rows99 | rows99fetch | rows99e`.

They decide NOTHING: every gate is read and in the ledger before any of these runs, no row here is a sentence, and a row that cannot be
made is printed VOID and leaves every read standing. Written 2026-12-06, tested on planted frames only (tests/test_p8_f6rows.py) — no
F6 bar is read before the session: every action refuses until F6's last bar and the session's hour have passed (`f6._after`) AND the
registration it describes has its (·, F6) row in the ledger. Nothing here re-decides a position: each table is made from the fills,
legs and forecasts the reads saved, re-priced only where a row says so (the bar-simulated maker, costs × 1.5, the 2,500 column) — and
the re-pricer must first give back the saved net of every position to 1e-6, or the action stops.

What each registration's Described line asks, and where it is made (the letters are the registrations'):
  rows91   (a) R89's statistic on F6's coin cells · (b) the parts per position, the hold, positions and USDT a day, the entries the
           funding floor skipped and their coins' next day against the basket · (c) the coins of F1–F5's lists / new in F6 · (d) by
           month · (e) the bar-simulated maker · (f) costs × 1.5 · (g) R90's rule on F6 · the 2,500 column.
  rows93   the four fill rules as the read wrote them; the bar-simulated maker and R91's taker beside; per rule and leg kind the fill
           share, the filled price against the bar's close, the price 15 minutes on, the unfilled legs' drift; the coins' split; by
           month (the read's); the 2,500 column.
  rows98   (a) R89's statistic for both files and the paired daily IC difference · (b) the paired difference of the two books' daily
           hedged net, the share of positions shared · (c) R91's rows for this book · C′'s rule rows · the 2,500 column.
  rows99   (a) the parts, the hold in days, exits by clause, skipped entries, by month, the halves, USDT a day · (b) the LITERAL
           one-day book · (c) the same rule on R98's forecast, (D) [→ output/allbook/r99c/, no ledger row] · (d) R91's and R93's
           rows beside, the share of position-days R91's book also held · (e) the coins' split · (f) costs × 1.5 · (g) (E)'s fill
           shares and the four fill rules · the 2,500 column.
  rowsdu1 <sentence>
           R118 (registered 2026-12-11): r91 | r93 | r98 | r98m | r99 | r99m | n60 — the sentence's saved positions with the hedge leg
           alone replaced by the other coins of the decision day's own block (decision DU1's finding: the registered basket holds
           coins that enter the list only later) → output/f6/rows/du1_<sentence>.{md,json}; no gate, no word, no ledger row.
  rows99fetch · rows99e
           (c)'s (E): the archive's trades for the name-days of (c)(D)'s legs → data/r99c_tape/, then R93's maker on them
           [→ output/allbook/r99cm/, no ledger row].
Outputs: output/f6/rows/<r91|r93|r98|r99|r99e>.md and .json. The verdict WORD the shared functions print for (c)'s two books is not a
sentence — R99's two sentences are (D) and (E) on R89's forecast, already read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import backtest as bt
from . import data, f6, universe

OUT = f6.OUT / "rows"
NAME99C, NAME99CM, TAPE99C = "r99c", "r99cm", Path("data/r99c_tape")       # R99's Described (c): R99's rule on R98's forecast, (D) and (E)
CAPACITY = 2_500                                                           # decision DA2: the same positions priced at 2,500 USDT a side
TOL = 1e-6
DAY = 288
GATE_KEYS = ("trades", "mean", "se", "t", "first_half", "last_half", "verdict")


# ---- the guard and the saved files -----------------------------------------------------------------------------------------------------
def _guard(*regs: str) -> None:
    f6._after("rows")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    for reg in regs:
        if not ((r["registration"] == reg) & (r["fold"] == "F6")).any():
            raise SystemExit(f"f6 rows: no ({reg}, F6) row in {bt.READS} — the described rows are written after the read, never before it")


def _days() -> pd.DatetimeIndex:
    return pd.date_range(f6.START, f6.END - pd.Timedelta(1, "ns"), freq="D")


def _fc(p: Path | str) -> pd.DataFrame:
    d = pd.read_parquet(p)
    d["t"] = pd.to_datetime(d["t"], utc=True)
    return d[(d["t"] >= f6.START) & (d["t"] < f6.END)].reset_index(drop=True)


def _fills(name: str) -> pd.DataFrame:
    f = pd.read_parquet(ab.OUT / name / "fills.parquet")
    for c in ("t", "entry_t", "exit_t"):
        f[c] = pd.to_datetime(f[c], utc=True)
    return f


def gate(name: str) -> dict | None:
    """A read's gate as it wrote it (None: not read, or void)."""
    p = ab.OUT / name / "gate.json"
    if not p.exists():
        return None
    g = json.loads(p.read_text())
    return {"book": name, **{k: g.get(k) for k in GATE_KEYS}}


def world(fc_path: Path | str) -> tuple[pd.DataFrame, bt.Market, bt.Costs]:
    """The forecast, the market and the costs exactly as `allbook.forward` loads them (the basket is the market's other coins)."""
    fc = _fc(fc_path)
    M = bt.market(sorted(fc["symbol"].astype(str).unique()), f6.END, f6.START)
    return fc, M, bt.load_costs(M.index, M.columns, f6.END, 1.0, close=M.close)


def costs_at(M: bt.Market, notional: int = bt.NOTIONAL, mult: float = 1.0) -> bt.Costs:
    """`backtest.load_costs` with the impact column of another size (`imp_<notional>`); the module's own size is put back."""
    old = bt.NOTIONAL
    bt.NOTIONAL = notional
    try:
        return bt.load_costs(M.index, M.columns, f6.END, mult, close=M.close)
    finally:
        bt.NOTIONAL = old


def decisions_of(fills: pd.DataFrame) -> pd.DataFrame:
    """The accepted decisions a saved book was priced from (`backtest.price`'s input; the index is the fills' id)."""
    d = fills[["id", "t", "symbol", "side", "size", "hold", "fold"]].set_index("id")
    d.index.name = None
    return d.assign(accepted=True, skip="")


def taker(dec: pd.DataFrame, M: bt.Market, C: bt.Costs, exec_: str = "taker") -> pd.DataFrame:
    return bt.price(dec, M, C, exec_, ab.TAKER_BPS, ab.MAKER_BPS)


def same_book(fills: pd.DataFrame, M: bt.Market, C: bt.Costs, what: str) -> pd.DataFrame:
    """The decisions of a saved book — after the re-pricer has given back every position's saved net (and the same unpriced rows)."""
    dec = decisions_of(fills)
    a, b = taker(dec, M, C)["net_bps"].to_numpy(), fills["net_bps"].to_numpy()
    if not (np.array_equal(np.isnan(a), np.isnan(b)) and (np.isnan(b).all() or np.nanmax(np.abs(a - b)) <= TOL)):
        raise SystemExit(f"f6 rows: the re-pricer does not give back {what}'s saved positions to {TOL:g} — no re-priced row is written (the read stands)")
    return dec


# ---- the rows --------------------------------------------------------------------------------------------------------------------------
def stat(label: str, fills: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """The registrations' statistic on a book (hedged net − 4 a position, `allbook.hedged_stats`) with the money's parts beside."""
    f = fills.dropna(subset=["net_bps"])
    if not len(f):
        return {"row": label, "trades": 0}
    g, per = ab.hedged_stats(f, days), len(f) / len(days)
    return {"row": label, **g, "net_unhedged": float(f["net_bps"].mean()), "gross": float(f["gross_bps"].mean()), "fee": float(f["fee_bps"].mean()), "other_cost": float(f["other_cost_bps"].mean()),
            "funding": float(f["funding_bps"].mean()), "a_day": per, "usdt_a_day": g["mean"] * per}


def parts(fills: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Means per priced position, bps (= USDT at 10,000): gross − fee − other cost + funding = net unhedged; + the hedge (the basket's move
    against the position) − 4 = the statistic. The hold in days; positions and USDT a day."""
    f = fills.dropna(subset=["net_bps"])
    if not len(f):
        return pd.DataFrame([{"positions": 0}])
    per, x = len(f) / len(days), float((f["hedged_net_bps"] - ab.HEDGE_BPS).mean())
    return pd.DataFrame([{"positions": int(len(f)), "a_day": per, "gross": float(f["gross_bps"].mean()), "fee": float(f["fee_bps"].mean()), "other_cost": float(f["other_cost_bps"].mean()),
                          "funding": float(f["funding_bps"].mean()), "net_unhedged": float(f["net_bps"].mean()), "hedge": float(-(f["side"] * f["mkt_bps"]).mean()), "hedged_net_minus_4": x,
                          "usdt_a_day": x * per, "usdt_a_day_unhedged": float(f["net_bps"].mean()) * per, "hold_days_median": float(f["hold"].median()) / DAY,
                          "share_past_one_day": float((f["hold"] > DAY).mean()), "share_at_the_cap": float((f["why"] == "cap").mean())}])


def by_clause_month(fills: pd.DataFrame, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, why, month = ab.book_rows(fills, days, days[0] + ab.HALF)
    return why, month


def old_names() -> set[str]:
    """The coins of F1–F5's lists (F1+F2's members, F3+F4's, F5's)."""
    return set(universe.screen_symbols()) | set(universe.screen_symbols(universe.F34_MEMBERS_CSV)) | set(universe.screen_symbols(universe.F5_MEMBERS_CSV))


def split_old_new(fills: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    is_old = fills["symbol"].astype(str).isin(old_names())
    return pd.DataFrame([stat("coins of F1–F5's lists", fills[is_old], days), stat("coins new in F6", fills[~is_old], days)])


def skipped_next_day(skipped: pd.DataFrame, M: bt.Market, C: bt.Costs) -> pd.DataFrame:
    """The entries the funding floor skipped, and what their coins did over the next day against the basket: each skipped row as if entered
    at the rule's instant (the next 5m bar) and held 288 bars — the coin's move minus the equal-weight basket's of the other coins, bps (a
    NEGATIVE number is a short that would have paid before costs and funding). A coin skipped at every hour of a day is many rows:
    the same statistic on the FIRST row of each name-day is beside."""
    cols = ["why", "rows", "name_days", "mean", "median", "share_below_0", "first_rows_mean", "first_rows_median"]
    if not len(skipped):
        return pd.DataFrame(columns=cols)
    s = skipped.assign(t=pd.to_datetime(skipped["t"], utc=True), symbol=skipped["symbol"].astype(str)).sort_values(["t", "symbol"], kind="mergesort")
    s = s[s["t"].isin(M.index) & s["symbol"].isin(M.columns)].reset_index(drop=True)
    dec = pd.DataFrame({"t": s["t"], "symbol": s["symbol"], "side": -1, "size": 1.0, "hold": ab.HOLD, "fold": "F6", "accepted": True})
    s["x"] = -taker(dec, M, C)["hedged_bps"].to_numpy()
    s["first"] = ~s.assign(day=s["t"].dt.floor("D")).duplicated(["symbol", "day"])
    rows = []
    for k, g in [("all", s), *s.groupby("why")]:
        x, x1 = g["x"].dropna(), g.loc[g["first"], "x"].dropna()
        rows.append({"why": k, "rows": int(len(g)), "name_days": int(g["first"].sum()), "mean": float(x.mean()), "median": float(x.median()), "share_below_0": float((x < 0).mean()),
                     "first_rows_mean": float(x1.mean()), "first_rows_median": float(x1.median())})
    return pd.DataFrame(rows, columns=cols)


def r90_on_f6(fc: pd.DataFrame, M: bt.Market, C: bt.Costs, days: pd.DatetimeIndex) -> pd.DataFrame:
    """R90's rule as registered there (`allbook.decisions`: hourly, the top tenth bought and the bottom tenth sold, one day a position,
    a taker), on F6's forecast — R90's own row form (net per trade; the hedged net beside)."""
    dec = ab.decisions(fc).assign(fold="F6")
    dec = bt.accept(dec[dec["t"].isin(M.index)].reset_index(drop=True), M.index, None)
    f = taker(dec, M, C)
    return pd.DataFrame([ab.row("R90's rule on F6: the book, taker", f, days), ab.row("its long side", f[f["side"] > 0], days), ab.row("its short side", f[f["side"] < 0], days)])


def literal_day(fc: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """R99's Described (b): at every 00:00 bar with n ≥ 10 forecasts, each of the ⌊n / 10⌋ lowest that passes the entry floor is sold at
    00:05 and closed at the next 00:05 — a coin selected again the next day pays both crossings (no exit clause, no cap: one day)."""
    d = ab.midnight(fc[["t", "symbol", "f"]].dropna()).assign(symbol=lambda x: x["symbol"].astype(str)).sort_values(["t", "f", "symbol"], kind="mergesort")
    F, rows = ab.day_funding(fund), []
    for t, g in d.groupby("t", sort=True):
        n = len(g)
        if n < ab.MIN_N:
            continue
        for s, f in zip(g["symbol"].tolist()[:n // ab.TENTH], g["f"].tolist()[:n // ab.TENTH]):
            fr = ab.last_funding(F, s, t)
            if np.isfinite(fr) and fr >= ab.FUND_ENTRY:
                rows.append({"t": t, "symbol": s, "side": -1, "size": 1.0, "signal": f, "why": "one_day", "hold": ab.HOLD, "fold": "F6", "block": 0})
    return pd.DataFrame(rows, columns=["t", "symbol", "side", "size", "signal", "why", "hold", "fold", "block"]).assign(accepted=True, skip="")


def held_hours(fills: pd.DataFrame) -> set:
    """The (coin, hourly bar) pairs a book's priced positions are held on: the decision bar and every hour before the exit's decision."""
    f = fills.dropna(subset=["net_bps"])
    return {(s, t + pd.Timedelta(hours=k)) for s, t, h in zip(f["symbol"].astype(str), pd.DatetimeIndex(f["t"]), f["hold"].astype(int)) for k in range(max(int(np.ceil(h / 12)), 1))}


def shared(mine: pd.DataFrame, theirs: pd.DataFrame) -> dict:
    """The share of `mine`'s priced positions that `theirs` also opened (the same coin at the same bar), and the share of its held
    coin-hours that `theirs` also holds."""
    a, b = mine.dropna(subset=["net_bps"]), theirs.dropna(subset=["net_bps"])
    ka, kb = set(zip(a["symbol"].astype(str), pd.DatetimeIndex(a["t"]))), set(zip(b["symbol"].astype(str), pd.DatetimeIndex(b["t"])))
    ha, hb = held_hours(mine), held_hours(theirs)
    return {"positions": len(ka), "their_positions": len(kb), "share_of_positions_they_also_opened": len(ka & kb) / len(ka) if ka else float("nan"),
            "share_of_held_coin_hours_they_also_hold": len(ha & hb) / len(ha) if ha else float("nan")}


def leg_costs(f: pd.DataFrame, M: bt.Market, C: bt.Costs) -> tuple[np.ndarray, np.ndarray]:
    """The coin's own taker leg of the entry's and the exit's day — as `allbook.maker93` picks it for a leg that crosses."""
    j = M.columns.get_indexer(f["symbol"])

    def oth(ts):
        dpos = C.days.get_indexer(pd.DatetimeIndex(ts).floor("D"))
        return np.where(dpos >= 0, C.taker_leg[np.maximum(dpos, 0), j], np.nan)
    return oth(f["entry_t"]), oth(f["exit_t"])


def leg_table(L: pd.DataFrame, ids) -> pd.DataFrame:
    """Per fill rule and leg kind, on the simulated legs: the share filled; the filled price against the bar's close R91 priced (bps,
    + = better); the price 15 minutes on against a filled order (− = adverse); seconds to the fill; the same drift on the legs NOT filled."""
    g = L[L["id"].isin(set(ids)) & L["sim"].eq(True)].copy()
    sgn = np.where(g["buy"], 1.0, -1.0)
    g["kind"] = np.where(g["leg"] == "e", "entry", "exit") + np.where(g["buy"], " buy", " sell")
    g["better"] = sgn * (g["bar_px"] - g["P"]) / g["bar_px"] * 1e4
    g["drift15"] = sgn * (g["cross_px"] - g["P"]) / g["P"] * 1e4
    rows = []
    for k, lab in ab.RULES93.items():
        for kind, x in [("all", g), *g.groupby("kind")]:
            fl = x[k].eq(True)
            rows.append({"rule": lab, "legs": kind, "n": int(len(x)), "fill_share": float(fl.mean()) if len(x) else np.nan, "filled_better_than_close": float(x.loc[fl, "better"].mean()),
                         "filled_drift15": float(x.loc[fl, "drift15"].mean()), "fill_s_median": float(x.loc[fl, f"{k}_s"].median()) if f"{k}_s" in x else np.nan,
                         "unfilled_drift15": float(x.loc[~fl, "drift15"].mean())})
    return pd.DataFrame(rows)


def maker_tables(mk: str, book: str, M: bt.Market, C: bt.Costs, days: pd.DatetimeIndex) -> dict:
    """A maker read's saved legs made into its described tables: the four rule books rebuilt from `legs.parquet` (the gate's must give
    back the saved `fills_volume.parquet` to 1e-6), the leg table, the coins' split of the gate's book, the 2,500 column."""
    out = ab.OUT / mk
    f = _fills(book).dropna(subset=["net_bps"]).reset_index(drop=True)
    L = pd.read_parquet(out / "legs.parquet")
    oe, ox = leg_costs(f, M, C)
    books = ab.maker_books(f, L, oe, ox)
    saved = pd.read_parquet(out / "fills_volume.parquet")
    if not (len(saved) == len(f) and np.nanmax(np.abs(books["vol"]["net_bps"].to_numpy() - saved["net_bps"].to_numpy())) <= TOL):
        raise ValueError(f"the rule books rebuilt from {out / 'legs.parquet'} are not the read's ({out / 'fills_volume.parquet'})")
    T = {"rules": pd.read_csv(out / "rows.csv"), "legs": leg_table(L, f["id"]), "split": split_old_new(books["vol"], days),
         "not_simulated": L.loc[L["id"].isin(set(f["id"])) & (L["why_taker"] != ""), "why_taker"].value_counts().rename_axis("why").reset_index(name="legs")}
    try:
        C25 = costs_at(M, CAPACITY)
        T["capacity"] = pd.DataFrame([stat("VOLUME-BEYOND at 10,000 a side (the gate's book)", books["vol"], days),
                                      stat(f"VOLUME-BEYOND, a crossing leg at {CAPACITY:,} a side", ab.maker_books(f, L, *leg_costs(f, M, C25))["vol"], days)])
    except Exception as e:                                                           # noqa: BLE001
        T["capacity"] = f"VOID — {e!r}"[:400]
    return T


# ---- the tables' files -----------------------------------------------------------------------------------------------------------------
class Rows:
    """A registration's described tables: each made on its own (one that cannot be made is printed VOID), written as .md and .json."""

    def __init__(self, name: str, title: str):
        self.name, self.title, self.s = name, title, []

    def add(self, title: str, fn):
        try:
            x = fn() if callable(fn) else fn
        except (Exception, SystemExit) as e:                                         # noqa: BLE001
            x = f"VOID — {e!r}"[:500]
        self.s.append((title, x))
        return x

    def write(self) -> dict:
        OUT.mkdir(parents=True, exist_ok=True)
        md = [f"# {self.title}\n", f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · DESCRIBED rows: they decide nothing and license nothing · bps a position = USDT at 10,000\n"]
        rep: dict = {}
        for title, x in self.s:
            if isinstance(x, pd.DataFrame):
                body, rep[title] = (x.round(4).to_markdown(index=False) if len(x) else "(no rows)"), json.loads(x.to_json(orient="records", date_format="iso"))
            elif isinstance(x, dict):
                body, rep[title] = "```\n" + json.dumps(x, indent=1, default=str) + "\n```", x
            else:
                body, rep[title] = str(x), str(x)
            md += [f"\n## {title}\n", body, "\n"]
        (OUT / f"{self.name}.md").write_text("\n".join(md))
        (OUT / f"{self.name}.json").write_text(json.dumps(rep, indent=1, default=str))
        print("\n".join(md), flush=True)
        return rep


def _gates(*names: str) -> pd.DataFrame:
    g = [gate(n) or {"book": n, "verdict": "not read (void, or its step did not run)"} for n in names]
    return pd.DataFrame(g)


def maker_row(saved: pd.DataFrame, dec: pd.DataFrame, M: bt.Market, C: bt.Costs, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The harness's bar-simulated maker on the same positions (an estimate; a leg within three bars of the span's end is unpriced)."""
    return pd.DataFrame([stat("the book as read (taker)", saved, days), stat("bar-simulated maker", taker(dec, M, C, "maker"), days)])


def x15_row(saved: pd.DataFrame, dec: pd.DataFrame, M: bt.Market, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The coin's own spread and impact × 1.5; the fee and the hedge's 4 bps unchanged."""
    return pd.DataFrame([stat("the book as read (taker)", saved, days), stat("costs × 1.5", taker(dec, M, costs_at(M, bt.NOTIONAL, 1.5)), days)])


def capacity_row(saved: pd.DataFrame, dec: pd.DataFrame, M: bt.Market, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Decision DA2's column: the same positions with the impact of 2,500 USDT a side (`imp_2500`); the gate is the 10,000 row."""
    return pd.DataFrame([stat("the book as read (taker, 10,000 a side)", saved, days), stat(f"{CAPACITY:,} a side", taker(dec, M, costs_at(M, CAPACITY)), days)])


MAKER_T = "the bar-simulated maker on the same positions (an estimate; a leg within three bars of the span's end is unpriced)"
X15_T = "costs × 1.5 (the coin's own spread and impact; the fee and the hedge's 4 unchanged)"
CAP_T = f"the capacity column (decision DA2): the same positions at {CAPACITY:,} USDT a side — the gate is the 10,000 row"
SPLIT_T = "the coins of F1–F5's lists against the coins new in F6"
NOT_READ = "not read — the sentence is void or its step did not run"


# ---- the four registrations ------------------------------------------------------------------------------------------------------------
def rows91() -> dict:
    from . import refitfwd as rf
    _guard(ab.REG91, ab.REG93)
    days, saved = _days(), _fills(ab.NAME91)
    fc, M, C = world(f6.FC["R89"])
    dec = same_book(saved, M, C, "R91")
    R = Rows("r91", "R91 on F6 — the described rows (a)–(g) (`ft2 f6 rows91`)")
    R.add("the gate as read (beside; nothing below changes it)", lambda: _gates(ab.NAME91))
    R.add("(a) R89's statistic on F6: the frozen file's pooled IC on F6's coin cells (one-sided)", lambda: pd.DataFrame([rf.ic_rows(fc, {})["this_file"]]))
    R.add("(b) per position: the money's parts, the hold, positions and USDT a day", lambda: parts(saved, days))
    R.add("(b) the exits by clause (mean = hedged net − 4)", lambda: by_clause_month(saved, days)[0])
    R.add("(b) the entries the funding floor skipped, and their coins' next day against the basket (bps; negative = a short would have paid)",
          lambda: skipped_next_day(pd.read_csv(ab.OUT / ab.NAME91 / "skipped.csv"), M, C))
    R.add(f"(c) {SPLIT_T}", lambda: split_old_new(saved, days))
    R.add("(d) by month of the decision", lambda: by_clause_month(saved, days)[1])
    R.add(f"(e) {MAKER_T}", lambda: maker_row(saved, dec, M, C, days))
    R.add(f"(f) {X15_T}", lambda: x15_row(saved, dec, M, days))
    R.add("(g) R90's rule as registered there, on F6 — the hourly long / short tenth held one day, a taker (R90's row: net per trade)", lambda: r90_on_f6(fc, M, C, days))
    R.add(CAP_T, lambda: capacity_row(saved, dec, M, days))
    return R.write()


def _maker_sections(R: Rows, T: dict | str, rules_title: str) -> None:
    if isinstance(T, str):
        R.add("the maker's tables", T)
        return
    R.add(rules_title, T["rules"])
    R.add("the legs: fill share per rule and leg kind; the filled price against the bar's close (+ = better); the price 15 minutes on (− = adverse); the unfilled legs' drift", T["legs"])
    R.add("the legs executed as the taker leg of the book, by reason (R93's Method (e))", T["not_simulated"])
    R.add(f"VOLUME-BEYOND: {SPLIT_T}", T["split"])
    R.add(f"the capacity column (decision DA2): a leg that crosses priced at {CAPACITY:,} USDT a side — the gate is the 10,000 row", T["capacity"])


def _tables(mk: str, book: str, M: bt.Market, C: bt.Costs, days: pd.DatetimeIndex) -> dict | str:
    if not (ab.OUT / mk / "legs.parquet").exists():
        return NOT_READ
    try:
        return maker_tables(mk, book, M, C, days)
    except Exception as e:                                                           # noqa: BLE001
        return f"VOID — {e!r}"[:500]


def rows93() -> dict:
    _guard(ab.REG91, ab.REG93)
    days, saved = _days(), _fills(ab.NAME91)
    _, M, C = world(f6.FC["R89"])
    dec = same_book(saved, M, C, "R91")
    R = Rows("r93", "R93 on F6 — the described rows (`ft2 f6 rows93`)")
    R.add("the gates as read (beside)", lambda: _gates(ab.NAME91, ab.NAME93))
    R.add(MAKER_T, lambda: maker_row(saved, dec, M, C, days))
    _maker_sections(R, _tables(ab.NAME93, ab.NAME91, M, C, days),
                    "the four fill rules on R91's positions, R91's taker beside (as the read wrote them: the halves, unhedged net, fee and other cost a round trip, the fill shares)")
    R.add("by month", f"VOLUME-BEYOND by month is in the read's own file: {ab.OUT / ab.NAME93 / 'read.md'}")
    return R.write()


def rows98() -> dict:
    from . import refitfwd as rf
    _guard(ab.REG91, ab.REG93, ab.REG98)
    days, saved, f91 = _days(), _fills(ab.NAME98), _fills(ab.NAME91)
    fc98, M, C = world(f6.FC["R98"])
    fc89 = _fc(f6.FC["R89"])
    dec = same_book(saved, M, C, "R98")
    R = Rows("r98", "R98 on F6 — the described rows (a)–(c) (`ft2 f6 rows98`)")
    R.add("the gates as read (beside)", lambda: _gates(ab.NAME91, ab.NAME93, ab.NAME98, ab.NAME98M))

    def a():
        mine = rf.ic_rows(fc98, {"R89's file": fc89})
        return pd.DataFrame([{"file": "R98's (the refit)", **mine["this_file"]}, {"file": "R89's (the frozen)", **rf.ic_rows(fc89, {})["this_file"]},
                             {"file": "paired daily difference, R98's − R89's", **{k: v for k, v in mine["paired"]["R89's file"].items() if k != "their_ic"}}])
    R.add("(a) R89's statistic for both files on F6's coin cells, and the paired difference of the daily ICs (HAC se)", a)
    R.add("(b) the two books' hedged net by entry day, paired on the days both enter: R98's − R91's (HAC se)", lambda: pd.DataFrame([rf.paired_books(saved, f91)]))
    R.add("(b) the positions the two books share (R98's against R91's)", lambda: pd.DataFrame([shared(saved, f91)]))
    R.add("(c) R91's rows for this book — the parts and the hold", lambda: parts(saved, days))
    R.add("(c) the exits by clause (mean = hedged net − 4)", lambda: by_clause_month(saved, days)[0])
    R.add("(c) by month of the decision", lambda: by_clause_month(saved, days)[1])
    R.add(CAP_T, lambda: capacity_row(saved, dec, M, days))
    T = _tables(ab.NAME98M, ab.NAME98, M, C, days)
    if isinstance(T, str):
        R.add("(C′) the maker on this book's positions", T)
    else:
        R.add("(C′) the four fill rules on this book's positions, as its read wrote them", T["rules"])
        R.add(f"(C′)'s capacity column (decision DA2): a leg that crosses priced at {CAPACITY:,} USDT a side", T["capacity"])
    return R.write()


def book99c() -> dict:
    """R99's Described (c), (D): R99's rule on R98's forecast, R99's own function and validity, NO guard and NO ledger row."""
    g = ab.forward(f6.FC["R98"], NAME99C, ab.REG99, guard=False, rule=ab.positions99, left="left_tenth", check=ab.check99)
    return {"book": NAME99C, **{k: g[k] for k in GATE_KEYS if k != "verdict"}}


def rows99() -> dict:
    from . import refitfwd as rf
    _guard(ab.REG91, ab.REG93, ab.REG99)
    days, saved, f91 = _days(), _fills(ab.NAME99), _fills(ab.NAME91)
    fc, M, C = world(f6.FC["R89"])
    dec = same_book(saved, M, C, "R99")
    R = Rows("r99", "R99 on F6 — the described rows (a)–(g) (`ft2 f6 rows99`)")
    R.add("(a) per position: the money's parts, the hold in days (median, the share kept past one day, the share at the cap), positions and USDT a day", lambda: parts(saved, days))
    R.add("(a) the halves (the first 90 days / the last 90; hedged net − 4)",
          lambda: pd.DataFrame([{k: v for k, v in stat("(D) as read", saved, days).items() if k in ("row", "trades", "mean", "first_half", "last_half")}]))
    R.add("(a) the exits by clause (mean = hedged net − 4)", lambda: by_clause_month(saved, days)[0])
    R.add("(a) the entries the funding floor skipped (rows of the 00:00 bars)",
          lambda: pd.read_csv(ab.OUT / ab.NAME99 / "skipped.csv")["why"].value_counts().rename_axis("why").reset_index(name="entries"))
    R.add("(a) by month of the decision", lambda: by_clause_month(saved, days)[1])

    def b():
        fund = data.load("funding_archive", columns=["symbol", "ts", "rate", "interval_h"], symbols=sorted(fc["symbol"].astype(str).unique()))
        lit = taker(literal_day(fc, fund[pd.to_datetime(fund["ts"], utc=True) < f6.END]), M, C)
        return pd.DataFrame([stat("(D) as read: kept while re-selected", saved, days), stat("the LITERAL one-day book: out at the next 00:05, a re-selected coin pays both crossings", lit, days)])
    R.add("(b) the literal one-day book, a taker (its last day's positions have no exit bar inside F6 and are unpriced)", b)
    R.add("(c) the same rule on the refit's forecast (R98's file), (D): hedged net − 4 a position — a described row, not a sentence; (E) is `ft2 f6 rows99e`'s", lambda: pd.DataFrame([book99c()]))
    R.add("(d) the gates as read: R91's and R93's beside this book's (D) and (E)", lambda: _gates(ab.NAME91, ab.NAME93, ab.NAME99, ab.NAME99M))
    R.add("(d) the share of this book's position-days that R91's book also held", lambda: {"share": rf.shared_share(saved, f91)})
    R.add(f"(e) {SPLIT_T}", lambda: split_old_new(saved, days))
    R.add(f"(f) {X15_T}", lambda: x15_row(saved, dec, M, days))
    T = _tables(ab.NAME99M, ab.NAME99, M, C, days)
    if isinstance(T, str):
        R.add("(g) for (E): the fill shares and R93's four fill rules", T)
    else:
        R.add("(g) for (E): R93's four fill rules, as the read wrote them (fill_e / fill_x = the share of entry / exit legs filled)", T["rules"])
        R.add("(g) for (E): the legs — fill share per rule and leg kind, the filled price against the bar's close, the price 15 minutes on", T["legs"])
        R.add(f"(E)'s capacity column (decision DA2): a leg that crosses priced at {CAPACITY:,} USDT a side", T["capacity"])
    R.add(CAP_T, lambda: capacity_row(saved, dec, M, days))
    return R.write()


def rows99fetch() -> dict:
    _guard(ab.REG91, ab.REG93, ab.REG99)
    p = ab.OUT / NAME99C / "fills.parquet"
    if not p.exists():
        raise SystemExit(f"f6 rows99fetch: no {p} — `ft2 f6 rows99` first ((c)'s (D))")
    return ab.tapefetch(fills=p, fills_md5=None, tape=TAPE99C, strict=False)


def rows99e() -> dict:
    """R99's Described (c), (E): R93's maker on (c)(D)'s positions — R93's validity on its legs, NO guard and NO ledger row."""
    _guard(ab.REG91, ab.REG93, ab.REG99)
    if not (ab.OUT / NAME99C / "gate.json").exists():
        raise SystemExit(f"f6 rows99e: no {ab.OUT / NAME99C / 'gate.json'} — `ft2 f6 rows99` first ((c)'s (D))")
    R = Rows("r99e", "R99 on F6 — the described row (c), (E): R99's rule on the refit's forecast, R93's maker (`ft2 f6 rows99e`)")

    def e():
        g = ab.maker93(NAME99CM, ab.REG99, guard=False, book=NAME99C, tape=TAPE99C)
        return pd.DataFrame([{"book": NAME99CM, **{k: g[k] for k in GATE_KEYS if k != "verdict"}}])
    x = R.add("(c) (E): VOLUME-BEYOND on (c)(D)'s positions, hedged net − 4 a position — a described row, not a sentence", e)
    if not isinstance(x, str):
        R.add("(c) (E): the four fill rules", lambda: pd.read_csv(ab.OUT / NAME99CM / "rows.csv"))
    return R.write()


# ---- R118: each hedged sentence's saved positions against the decision day's OWN block ---------------------------------------------------
# docs/PLAN.md §8 R118 (REGISTERED 2026-12-11 12:35 UTC on Vadim's "Yes, let's go with all three as recommended"; written after its
# commit 40e3549). DESCRIBED: no gate, no word, no ledger row; it turns no CLEARS into anything else and no FAILS into anything. Per
# sentence, AFTER its own read: the read's saved positions, every price, cost, fee and funding number as saved — ONLY the hedge leg
# replaced: the equal-weight basket of the OTHER coins of the block in force on the position's decision day (`hedgebuy.baskets`, as DU1
# ran it on the four samples) where the read subtracted `backtest.basket` on every name of the forecast file; the 4 bps unchanged.
DU1_TOL = 1e-6                                                             # bps: the saved basket reproduced on every position
DU1_MEAN_TOL = 1e-9                                                        # bps: the registered mean from the saved columns
DU1_SHARE = 0.99                                                           # a day's-block basket for at least this share of positions


def du1_books() -> dict[str, tuple]:
    """sentence → (the registrations whose (·, F6) ledger rows must exist, its name, the saved positions, the book whose gate.json holds
    the registered row, the forecast file the saved basket was built on, the list whose blocks are the day's own)."""
    from . import f6next
    A = ab.OUT
    return {
        "r91": ((ab.REG91,), "R91 — the taker's held short", A / ab.NAME91 / "fills.parquet", ab.NAME91, f6.FC["R89"], f6.COINS_CSV),
        "r93": ((ab.REG93,), "R93 — R91's positions with the maker's legs (VOLUME-BEYOND, the gate's rule)", A / ab.NAME93 / "fills_volume.parquet", ab.NAME93, f6.FC["R89"], f6.COINS_CSV),
        "r98": ((ab.REG98,), "R98 — its taker sentence (the refit's forecast)", A / ab.NAME98 / "fills.parquet", ab.NAME98, f6.FC["R98"], f6.COINS_CSV),
        "r98m": ((ab.REG98,), "R98 — its maker sentence (VOLUME-BEYOND)", A / ab.NAME98M / "fills_volume.parquet", ab.NAME98M, f6.FC["R98"], f6.COINS_CSV),
        "r99": ((ab.REG99,), "R99 (D) — the one-day book, a taker (also R108's F6 row on the sixty)", A / ab.NAME99 / "fills.parquet", ab.NAME99, f6.FC["R89"], f6.COINS_CSV),
        "r99m": ((ab.REG99,), "R99 (E) — the one-day book with the maker's legs (VOLUME-BEYOND)", A / ab.NAME99M / "fills_volume.parquet", ab.NAME99M, f6.FC["R89"], f6.COINS_CSV),
        "n60": (f6next.FIRST, "R108 — its F6 row on the next sixty (ranks 61–120; the other coins of that day's next-sixty block)", A / f6next.NAME / "fills.parquet", f6next.NAME, f6next.FC,
                f6next.N60_COINS_CSV)}


def du1_reprice(f: pd.DataFrame, close: pd.DataFrame, L: pd.DataFrame, fc_names: list[str], days: pd.DatetimeIndex) -> tuple[dict, dict, pd.DataFrame]:
    """(the registered / re-priced / paired rows, the validity numbers, the positions with both baskets). `f`: a read's saved positions;
    `close`: the 5m closes of the list's and the forecast file's names; `L`: block, symbol. A position without a day's-block basket of
    `hedgebuy.MIN_NAMES` other coins keeps the registered hedge and is listed. The statistic is the read's own (`allbook.hedged_stats`)."""
    from . import hedgebuy as hg
    from .ceiling import day_lags
    f = f.dropna(subset=["net_bps"]).reset_index(drop=True)
    b = hg.baskets(f, close, L, fc_names)
    side, mkt = f["side"].to_numpy(dtype=float), f["mkt_bps"].to_numpy(dtype=float)
    has = (b["S_bps"].notna() & (b["n_S"] >= hg.MIN_NAMES)).to_numpy()
    new_mkt = np.where(has, b["S_bps"].to_numpy(dtype=float), mkt)
    g = f.assign(mkt_bps=new_mkt, hedged_net_bps=f["hedged_net_bps"].to_numpy(dtype=float) - side * (new_mkt - mkt))
    old, new = ab.hedged_stats(f, days), ab.hedged_stats(g, days)
    dx = g["hedged_net_bps"].to_numpy() - f["hedged_net_bps"].to_numpy()
    d = bt.trade_stats(dx, f["size"].to_numpy(dtype=float), pd.DatetimeIndex(f["t"]).floor("D"), days, day_lags(ab.CAP_BARS))
    with np.errstate(invalid="ignore"):
        err_a = float(np.nanmax(np.abs(b["A_bps"].to_numpy() - mkt))) if b["A_bps"].notna().any() else np.nan
    v = {"positions": int(len(f)), "unmatched_stamps": int(b["own_bps"].isna().sum()), "saved_basket_not_reproduced": int(b["A_bps"].isna().sum()), "max_err_saved_basket_bps": err_a,
         "max_err_saved_hedged_bps": float(np.max(np.abs(f["hedged_net_bps"].to_numpy(dtype=float) - (f["net_bps"].to_numpy(dtype=float) - side * mkt)))),
         "with_a_days_block_basket": int(has.sum()), "share_with_a_days_block_basket": float(has.mean()),
         "own_coin_in_its_days_block": float(np.nanmean(b["own_in_block"].to_numpy())) if b["own_in_block"].notna().any() else 0.0,
         "names_registered_basket_median": float(b["n_A"].median()), "names_days_block_basket_median": float(b.loc[has, "n_S"].median()) if has.any() else np.nan}
    rows = {"registered": old, "repriced": new, "paired": {"trades": int(d["n"]), "mean": d["mean"], "se": d["se"], "t": d["mean"] / d["se"] if d["se"] else np.nan},
            "registered_basket_mean": float(np.mean(mkt)), "days_block_basket_mean": float(b.loc[has, "S_bps"].mean()) if has.any() else np.nan}
    pos = pd.concat([f[["id", "t", "symbol", "side", "entry_t", "exit_t", "net_bps", "mkt_bps", "hedged_net_bps"]], b], axis=1).assign(left_at_the_registered_hedge=~has, repriced_hedged_net_bps=g["hedged_net_bps"])
    return rows, v, pos


def du1_valid(v: dict, registered: dict, g: dict | None) -> list[str]:
    """R118's Validity line: what fails (empty = PASS). `g`: the read's own gate row (None: no gate.json)."""
    bad = []
    if v["unmatched_stamps"] or v["saved_basket_not_reproduced"] or not v["max_err_saved_basket_bps"] <= DU1_TOL:
        bad.append(f"the saved basket is not reproduced on every position (max error {v['max_err_saved_basket_bps']} bps, {v['unmatched_stamps']} stamps unmatched, {v['saved_basket_not_reproduced']} without a basket)")
    if not v["max_err_saved_hedged_bps"] <= DU1_TOL:
        bad.append(f"the saved hedged net is not net − side × basket (max error {v['max_err_saved_hedged_bps']} bps)")
    if g is None or g.get("mean") is None:
        bad.append("no registered row to reproduce (the read's gate.json is absent)")
    elif g.get("trades") != registered["trades"] or not abs(g["mean"] - registered["mean"]) <= DU1_MEAN_TOL or not abs(g["se"] - registered["se"]) <= DU1_MEAN_TOL:
        bad.append(f"the registered row is not reproduced from the saved columns (gate.json {g.get('trades')} / {g['mean']} / {g['se']}; here {registered['trades']} / {registered['mean']} / {registered['se']})")
    if not v["share_with_a_days_block_basket"] >= DU1_SHARE:
        bad.append(f"a day's-block basket for {v['share_with_a_days_block_basket']:.4f} of positions, under {DU1_SHARE}")
    if v["own_coin_in_its_days_block"] != 1.0:
        bad.append(f"the own coin is inside its day's block on {v['own_coin_in_its_days_block']:.4f} of positions, not all")
    return bad


def rows_du1(which: str) -> dict:
    """`ft2 f6 rowsdu1 <sentence>` — R118's ONE described row for one hedged sentence, after that sentence's own read."""
    from . import hedgebuy as hg
    books = du1_books()
    if which not in books:
        raise SystemExit(f"f6 rowsdu1: one of {', '.join(books)}")
    regs, label, path, book, fc_path, list_csv = books[which]
    _guard(*regs)
    if not Path(path).exists():
        raise SystemExit(f"f6 rowsdu1 {which}: no {path} — the sentence is void or its step did not run; R118's row is not made for it")
    days = _days()
    f = pd.read_parquet(path)
    for c in ("t", "entry_t", "exit_t"):
        f[c] = pd.to_datetime(f[c], utc=True)
    L = pd.read_csv(list_csv, usecols=["block", "symbol"])
    L["block"], L["symbol"] = pd.to_datetime(L["block"], utc=True), L["symbol"].astype(str)
    lnames, fnames = sorted(L["symbol"].unique()), sorted(_fc(fc_path)["symbol"].astype(str).unique())
    close = bt.market(sorted(set(lnames) | set(fnames)), f6.END, f6.START).close
    close.columns = [str(c) for c in close.columns]
    rows, v, pos = du1_reprice(f, close, L, fnames, days)
    v.update(names_list=len(lnames), names_forecast=len(fnames), forecast_names_outside_the_list=len(set(fnames) - set(lnames)), list=str(list_csv), positions_file=str(path))
    g = gate(book)
    bad = du1_valid(v, rows["registered"], g)
    v["status"] = "PASS" if not bad else "FAIL — this row alone is void: " + "; ".join(bad)
    R = Rows(f"du1_{which}", f"R118 — {label}: the same positions with the other coins of the decision day's own block as the hedge (`ft2 f6 rowsdu1 {which}`). DESCRIBED — no gate, no word, "
                             "no ledger row; the registered sentence stands as read")
    R.add("validity (read first; a failure voids this row alone)", v)

    def table():
        if bad:
            raise SystemExit(v["status"])
        keys = ("trades", "mean", "se", "t", "first_half", "last_half")
        return pd.DataFrame([{"row": "as registered: hedged with every name of the forecast file (`backtest.basket`), − 4", **{k: rows["registered"].get(k) for k in keys}},
                             {"row": "re-priced: hedged with the other coins of the decision day's own block, − 4", **{k: rows["repriced"].get(k) for k in keys}},
                             {"row": "the paired difference a position (re-priced − registered)", **{k: rows["paired"].get(k) for k in keys}}])
    R.add("the row — bps a position (the registered statistic's own estimator, day-clustered)", table)
    left = pos[pos["left_at_the_registered_hedge"]][["id", "t", "symbol", "n_S"]]
    R.add(f"positions left at the registered hedge (no day's-block basket of {hg.MIN_NAMES} other coins)", left if len(left) else "none")
    if not bad:
        OUT.mkdir(parents=True, exist_ok=True)
        pos.to_parquet(OUT / f"du1_{which}_positions.parquet", index=False)

    def gap():
        D = hg.split_days("F6" if which != "n60" else "F6, the next sixty", L, close.reindex(columns=lnames), f6.START, f6.END)
        return hg.split_table(D, "all")
    R.add("the basket's gap a day on F6 (every list name minus the day's block, bps a day) and its split — NOT YET members, PAST = RETURNS + GONE; KNOWN = the day's block and PAST together", gap)
    return R.write()


ACTIONS = {"rows91": rows91, "rows93": rows93, "rows98": rows98, "rows99": rows99, "rows99fetch": rows99fetch, "rows99e": rows99e}      # `rowsdu1 <sentence>` takes its sentence: `f6.main` calls `rows_du1` itself
