"""Decision EQ (Vadim's "recorder", 2026-12-28; docs/PLAN.md P8): Hyperliquid's `xyz` order books of the stock perpetuals, recorded forward
on the serve host through the weekend book's paper sessions — what cannot be had later. No order, no key: the venue's public `info` call.
Runbook: docs/SERVE.md ("ft2-hlbook").

UNREAD: the files this module writes are opened by NO code — not by this module, not by a script — until a registration or a decision of
Vadim's names the root. Nothing here parses a price or a size: an answer is written as it came, and `status` reads the sweep log alone.

One run a weekend (`python -m ft2.hlbook run`, started by its own timer at 17:10 New York on Sunday and Monday, the paper job's evenings;
it exits at once when no session holds the clock). The window is the paper job's own depth window (`wkpaper.session`: T1 − 30 min … the
exit bar's close + 10 min), every 30 s on the clock:

  each of the 27 markets (`ft2/hl_xyz_names_20261228.csv`: the names of this exchange's 29 that the venue lists — SPY and QQQ have none)
  asked twice — the book as it stands (20 levels a side) and the same at 4 significant figures (20 coarser levels, reaching further out)
  → data/raw/external/hl_xyz_book_live/book_<saturday>.tsv.gz      a line: the instant the request was sent (ms), the market, 0 or 4,
                                                                    the answer's bytes
  → output/hlbook/poll_log.csv                                      a row a sweep: answers written, failed, seconds, the last error

A failed call is counted and skipped; a rate-limit answer (HTTP 429) silences the connection for a minute. A restart inside the window
appends (a concatenation of gzip members is a valid file). This job shares no file, folder or code path with the paper job's writes:
`ft2/wkpaper.py` is imported for the calendar alone and is not edited.

  python -m ft2.hlbook run        the weekend's session (the timer's call)
  python -m ft2.hlbook status     one line from the sweep log (no book file is opened)
  python -m ft2.hlbook rehearse   three sweeps NOW into a temporary folder, counted, timed and deleted — off-session only
"""
from __future__ import annotations

import csv
import gzip
import http.client
import json
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import pandas as pd

from . import wkpaper as wk

HOST = "api.hyperliquid.xyz"
HERE = Path(__file__).resolve().parent
NAMES = HERE / "hl_xyz_names_20261228.csv"
ROOT = Path("data/raw/external/hl_xyz_book_live")                  # this recorder's own root — not the sealed hourly bars', not the paper job's
OUT = Path("output/hlbook")
STEP = 30                                                          # seconds between sweeps, on the clock (the paper job's)
KINDS = (0, 4)                                                     # 0 = the book as it stands; 4 = aggregated to 4 significant figures
LOG_HEADER = "poll_ms,saturday,ok,failed,seconds,last_error\n"
UNREAD = ("UNREAD (fluxtrader2, decision EQ, 2026-12-28; PLAN P8). Hyperliquid xyz order books recorded on the weekend paper sessions, the\n"
          "venue's answers as they came. No code may open these files until a registration or a decision of Vadim's names this root.\n"
          "Written by ft2/hlbook.py, which parses nothing of them.\n")


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


def _ms(t: pd.Timestamp) -> int:
    return int(t.value // 10**6)


def _log(msg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{utcnow():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with (OUT / "runs.log").open("a") as f:
        f.write(line + "\n")


def coins() -> list[str]:
    with NAMES.open() as f:
        c = [r["coin"] for r in csv.DictReader(f)]
    assert len(c) == 27 and len(set(c)) == 27 and all(x.startswith("xyz:") for x in c), "the frozen list is 27 xyz markets"
    return c


class RateLimited(RuntimeError):
    pass


class Http:
    """One keep-alive connection to the venue's public API (standard library). A failed call reconnects and is tried once more; a 429
    is raised at once and nothing is sent for a minute."""

    def __init__(self, host: str = HOST, timeout: float = 8.0):
        self.host, self.timeout, self.c, self.blocked_until = host, timeout, None, 0.0

    def close(self) -> None:
        try:
            if self.c is not None:
                self.c.close()
        finally:
            self.c = None

    def book(self, coin: str, kind: int, tries: int = 2) -> bytes:
        if time.time() < self.blocked_until:
            raise RateLimited(f"waiting {self.blocked_until - time.time():.0f} s more after a rate-limit answer; nothing sent")
        payload = {"type": "l2Book", "coin": coin, **({"nSigFigs": kind} if kind else {})}
        err = None
        for i in range(tries):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(self.host, timeout=self.timeout)
                self.c.request("POST", "/info", body=json.dumps(payload), headers={"Content-Type": "application/json", "User-Agent": "ft2-hlbook/1"})
                r = self.c.getresponse()
                body = r.read()
                if r.status == 429:
                    self.blocked_until = time.time() + 60.0
                    raise RateLimited("HTTP 429")
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {body[:80]!r}")
                return body
            except RateLimited:
                self.close()
                raise
            except Exception as e:                                 # noqa: BLE001 — retried once, then raised with the cause
                err = e
                self.close()
                if i < tries - 1:
                    time.sleep(0.3)
        raise RuntimeError(f"l2Book {coin} failed after {tries} tries: {err!r}")


def is_book(body: bytes) -> bool:
    """The answer LOOKS like a book — an object that names its levels; nothing of it is parsed (an unknown market answers otherwise)."""
    return body.startswith(b"{") and b'"levels"' in body and b"\n" not in body and b"\t" not in body


class BookFile:
    """The weekend's gzip stream, sync-flushed after every sweep; a restart appends a member."""

    def __init__(self, saturday, root: Path | None = None):
        root = ROOT if root is None else root
        root.mkdir(parents=True, exist_ok=True)
        note = root / "UNREAD.txt"
        if not note.exists():
            note.write_text(UNREAD)
        self.path = root / f"book_{saturday:%Y%m%d}.tsv.gz"
        self.g = gzip.open(self.path, "ab", compresslevel=6)

    def write(self, chunks: list[bytes]) -> None:
        self.g.write(b"".join(chunks))
        self.g.flush(zlib.Z_SYNC_FLUSH)

    def close(self) -> None:
        if self.g is not None:
            self.g.close()
        self.g = None


def sweep(names: list[str], http, f: BookFile, saturday, now_fn=utcnow, log_dir: Path | None = None) -> tuple[int, int]:
    """One sweep: every market, both kinds; each line carries the instant ITS request was sent. A failed call is counted and skipped."""
    t0, chunks, bad, err = now_fn(), [], 0, ""
    want = len(names) * len(KINDS)
    for c in names:
        for k in KINDS:
            try:
                sent = _ms(now_fn())
                body = http.book(c, k)
                if not is_book(body):
                    raise RuntimeError(f"not a book: {body[:60]!r}")
                chunks.append(f"{sent}\t{c}\t{k}\t".encode() + body + b"\n")
            except RateLimited as e:
                err = repr(e)
                bad = want - len(chunks)
                break
            except Exception as e:                                 # noqa: BLE001
                bad += 1
                err = repr(e)
        else:
            continue
        break
    if chunks:
        f.write(chunks)
    log = (OUT if log_dir is None else log_dir) / "poll_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text(LOG_HEADER)
    with log.open("a") as h:
        h.write(f"{_ms(t0)},{saturday},{len(chunks)},{bad},{(now_fn() - t0).total_seconds():.1f},{err[:120].replace(',', ';')}\n")
    return len(chunks), bad


def _until(t: pd.Timestamp, now_fn=utcnow, sleep=time.sleep) -> None:
    while True:
        left = (t - now_fn()).total_seconds()
        if left <= 0:
            return
        sleep(min(left, 20.0))


def loop(w: pd.Series, names: list[str], http, now_fn=utcnow, sleep=time.sleep) -> dict:
    """Every STEP seconds on the clock from the window's start (or now, if later) to its end — the paper job's own loop."""
    tot = {"sweeps": 0, "ok": 0, "failed": 0}
    _until(w.dstart - pd.Timedelta(seconds=STEP), now_fn, sleep)
    f = BookFile(w.saturday)
    try:
        while True:
            now = now_fn()
            nxt = pd.Timestamp((now.value // (STEP * 10**9) + 1) * STEP * 10**9, tz="UTC")
            if nxt >= w.dend:
                break
            _until(nxt, now_fn, sleep)
            try:
                ok, bad = sweep(names, http, f, w.saturday, now_fn)
            except Exception as e:                                 # noqa: BLE001 — a sweep that cannot be written is lost, the loop goes on
                ok, bad = 0, len(names) * len(KINDS)
                _log(f"sweep failed: {e!r}")
            tot["sweeps"] += 1; tot["ok"] += ok; tot["failed"] += bad
    finally:
        f.close()
    return tot


def run(now_fn=utcnow, sleep=time.sleep, http_factory=Http) -> None:
    now = now_fn()
    w = wk.session(now)
    if w is None:
        _log("no session now")
        return
    names = coins()
    _log(f"session {w.saturday}: books {w.dstart:%Y-%m-%d %H:%M} → {w.dend:%H:%M} UTC, {len(names)} markets × {len(KINDS)} kinds")
    tot = loop(w, names, http_factory(), now_fn, sleep)
    _log(f"books {w.saturday}: {tot}")


def status() -> None:
    log = OUT / "poll_log.csv"
    if not log.exists():
        print("hlbook: no weekend yet")
        return
    d = pd.read_csv(log)
    last = str(d.saturday.iloc[-1])
    g = d[d.saturday.astype(str) == last]
    f = ROOT / f"book_{last.replace('-', '')}.tsv.gz"
    print(f"hlbook: weekends {d.saturday.nunique()} | last {last} sweeps {len(g)} answers ok {int(g.ok.sum())} failed {int(g.failed.sum())} "
          f"median {g.seconds.median():.1f} s max {g.seconds.max():.1f} s" + (f" | file {f.stat().st_size / 1e6:.1f} MB" if f.exists() else " | NO FILE"))


def rehearse(n: int = 3) -> None:
    """Off-session: n sweeps now into a temporary folder — counted, timed, deleted. Prints no price (it parses none)."""
    if wk.session(utcnow()) is not None:
        raise SystemExit("hlbook: a session is running — no rehearsal inside one")
    tmp = Path(tempfile.mkdtemp(prefix="hlbook_rehearse_"))
    try:
        names, http, f = coins(), Http(), BookFile(utcnow().date(), root=tmp)
        for i in range(n):
            t = time.time()
            ok, bad = sweep(names, http, f, "rehearsal", log_dir=tmp)
            print(f"rehearsal sweep {i + 1}: answers ok {ok} of {len(names) * len(KINDS)}, failed {bad}, {time.time() - t:.1f} s", flush=True)
            time.sleep(2.0)
        f.close()
        lines = sum(1 for _ in gzip.open(f.path, "rb"))
        print(f"rehearsal: {lines} lines, {f.path.stat().st_size / 1e3:.0f} kB gzipped → {n} sweeps ≈ {f.path.stat().st_size / n * 450 / 1e6:.1f} MB a weekend; deleted")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    {"run": run, "status": status, "rehearse": rehearse}.get(action, lambda: sys.exit(__doc__))()
