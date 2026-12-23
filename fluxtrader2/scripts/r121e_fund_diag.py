"""R121 half E — which positions fail AMENDMENT 2 (iii)'s funding clause, STAMPS ONLY.

Written 2026-12-23 after `ncheck` answered `positions_failing_the_funding_clause: 2` (e_check.json c409eec2…, pass false) without
naming them. Runs `ncheck`'s own path (`_n_setup`, `_n_e_frames`, `n_half_cells` — the frame cut at E's last exit bar) and prints, per
failing position, the name, the night, the hold's two stamps and the name's funding stamps around them. No return, no side, no price,
no funding rate and no mean is computed, printed or written; e_check.json is not rewritten; nothing of the ledger is touched.

  FT2_COMMIT=<id> FT2_R121_HOLIDAYS_KR=… _HK=… _TW=… _CN=… python -u scripts/r121e_fund_diag.py
"""
from __future__ import annotations

import json

import pandas as pd

from ft2 import tradfi as T


def main() -> None:
    commit, e_line = T._n_guards()
    if e_line is not None:
        raise SystemExit("half E is READ — this count belongs before it")
    S = T._n_setup(commit, ["E (the funding clause's stamps, no return)"])
    X = T._n_e_frames(S)
    c, g, pos, n_dates, bad_cost, bad_fund = T.n_half_cells("E", S["nm"], S["nights"], X["perp"], X["legs"], X["fund"], X["Q"], S["hol"], S["v2"]["cut"])
    F = {k: pd.DatetimeIndex(v.ts.sort_values()) for k, v in X["fund"].groupby("symbol")}
    bars = {k: v.open_time for k, v in X["perp"].groupby("symbol")}
    bad = pos[~pos.fund_ok]
    print(f"\npositions {len(pos)} on {n_dates} dates; failing the funding clause: {len(bad)} (the check said {bad_fund}); cells failing it (with or without a side): "
          f"{int((~g.fund_ok).sum())} of {len(g)}", flush=True)
    out = []
    for r in bad.itertuples():
        a, z = r.t1 + T.BAR, r.tx + T.BAR
        idx = F.get(r.symbol, pd.DatetimeIndex([]))
        b = idx[idx <= a]
        step = (b[-1] - b[-2]) if len(b) >= 2 else None
        row = {"symbol": r.symbol, "market": r.utype, "night": str(r.day), "entry_bar_close": str(a), "exit_bar_close": str(z),
               "first_bar": str(bars[r.symbol].min()), "funding_stamps": int(len(idx)), "first_funding_stamp": str(idx.min()) if len(idx) else None,
               "stamps_at_or_before_entry": int(len(b)), "last_three_before_entry": [str(x) for x in b[-3:]], "step_before_entry": str(step),
               "entry_minus_last_stamp": str(a - b[-1]) if len(b) else None, "stamps_inside_hold": [str(x) for x in idx[(idx > a) & (idx <= z)]],
               "first_two_after_hold": [str(x) for x in idx[idx > z][:2]]}
        if step is not None and step > pd.Timedelta(0):
            due, miss = b[-1] + step, []
            while due <= z:
                if due > a and not ((idx >= due - pd.Timedelta(seconds=1)) & (idx <= due + pd.Timedelta(seconds=1))).any():
                    miss.append(str(due))
                due += step
            row["due_inside_hold_and_missing"] = miss
            row["why"] = ("the last stamp is more than one interval before the entry" if a - b[-1] > step else "a stamp due inside the hold is missing" if miss else "?")
        else:
            row["why"] = "fewer than two stamps at or before the entry (no interval to speak of)"
        steps = pd.Series(idx[1:] - idx[:-1]).value_counts().head(4)
        row["the_names_steps"] = {str(k): int(v) for k, v in steps.items()}
        out.append(row)
        print(json.dumps(row, indent=1), flush=True)
    print(f"\nR121E_FUND_DIAG_DONE {len(out)}", flush=True)


if __name__ == "__main__":
    main()
