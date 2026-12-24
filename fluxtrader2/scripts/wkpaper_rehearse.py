#!/usr/bin/env python3
"""A rehearsal of `ft2 wkpaper run` (decision EI1) against the LIVE exchange, in a scratch folder — never output/wkpaper, never the
depth root. Run ON the serve host after any change to ft2/wkpaper.py and before the next Sunday (docs/SERVE.md):

    cd ~/fluxtrader2 && PYTHONPATH=. ~/ft2-venv/bin/python scripts/wkpaper_rehearse.py 2026-12-19 10 /tmp/wkreh

The whole session of a PASSED weekend is replayed by the real `run` — both threads, the real calls — on a clock that starts 59 minutes
before that weekend's T1 and runs SPEED× (10 → about 26 minutes). The bars are that weekend's own (the kline call serves the past), so
the decision and the mark's hedged move are that weekend's, to be held against a record of it (2026-12-19: R124's cells). The books are
TODAY's, stamped with the rehearsal's clock: the costs and every net number in this folder mean nothing — the plumbing is what is
checked. One depth sweep every 30 REAL seconds, so the exchange's weight a minute is the live session's. It refuses a weekend whose
real session is not over. Delete the folder afterwards."""
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(saturday: str, speed: float, root: str) -> int:
    from ft2 import wkpaper as wk
    w = wk.weekend(date.fromisoformat(saturday))
    if wk.utcnow() < w.dend:
        print(f"{saturday}: its session is not over — a rehearsal replays a passed weekend only")
        return 2
    os.makedirs(root, exist_ok=False)
    os.chdir(root)
    real0, fake0 = time.time(), w.t1 - pd.Timedelta(minutes=59)
    wk.STEP = int(30 * speed)
    wk.run(lambda: fake0 + pd.Timedelta(seconds=(time.time() - real0) * speed), lambda s: time.sleep(s / speed))
    print(f"rehearsal of {saturday} done in {(time.time() - real0) / 60:.1f} min → {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], float(sys.argv[2]), sys.argv[3]))
