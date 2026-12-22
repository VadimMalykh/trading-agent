"""R121's validity (3): each market's trading days from two of its stocks' OWN daily bar dates — the word for `ft2 tradfi nread`.

DATES ONLY: Yahoo's chart file is asked for the stocks' daily bars and nothing but the bars' dates is read; no price is printed or
kept, no file is written. These are the home exchanges' stocks, not the perpetuals: no bar, quote or funding row of a contract is
touched. A weekday inside the span on which NEITHER stock has a bar is a holiday of that market; a day on which only one has a bar
is printed and left a trading day (a halt of one stock).

    python scripts/r121_days.py                       # the registration's span, 2026-08-01 … 2027-03-16 (run in the session, after F6's end)
    python scripts/r121_days.py 2026-06-01 2026-09-14 # any span — the check of 2026-12-22: Korea must give 06-03, 07-17, 08-17 (R120's (3))
→ prints   FT2_R121_HOLIDAYS_KR=… FT2_R121_HOLIDAYS_HK=… FT2_R121_HOLIDAYS_TW=… FT2_R121_HOLIDAYS_CN=…   for the chain's launch line.
"""
import json
import sys
import urllib.request
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

STOCKS = {"KR": (("005930.KS", "000660.KS"), "Asia/Seoul"), "HK": (("0700.HK", "1810.HK"), "Asia/Hong_Kong"),
          "TW": (("2330.TW", "2454.TW"), "Asia/Taipei"), "CN": (("600519.SS", "601318.SS"), "Asia/Shanghai")}
UA = {"User-Agent": "Mozilla/5.0"}


def bar_dates(ticker: str, tz: str, start: date, end: date) -> set:
    """The home dates of the stock's daily bars in [start, end] — the `timestamp` list alone is read."""
    p1 = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp()) - 86400
    p2 = int(datetime(end.year, end.month, end.day, tzinfo=timezone.utc).timestamp()) + 2 * 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
        stamps = json.loads(r.read())["chart"]["result"][0].get("timestamp") or []
    z = ZoneInfo(tz)
    return {d for d in (datetime.fromtimestamp(t, z).date() for t in stamps) if start <= d <= end}


def main(start: date, end: date) -> None:
    words = []
    for code, (pair, tz) in STOCKS.items():
        try:
            a, b = (bar_dates(t, tz, start, end) for t in pair)
        except Exception as e:                                       # noqa: BLE001
            print(f"{code}: NOT FETCHED ({e!r}) — no word for this market")
            continue
        days = [d for d in (start + timedelta(days=i) for i in range((end - start).days + 1)) if d.weekday() < 5]
        hol = [d for d in days if d not in a and d not in b]
        one = [d for d in days if (d in a) != (d in b)]
        last = max(a | b) if a | b else None
        print(f"{code} ({pair[0]}, {pair[1]}): weekdays {len(days)}, bars {len(a)} / {len(b)}, the last bar {last}; holidays {len(hol)}: {[str(d) for d in hol]}"
              + (f"; ONE stock only (left a trading day): {[str(d) for d in one]}" if one else ""))
        if last is None or last < end - timedelta(days=4):
            print(f"   WARNING: the bars stop at {last}, before the span's end {end} — the later weekdays are NOT holidays; run this after the span has passed")
        words.append(f"FT2_R121_HOLIDAYS_{code}={','.join(str(d) for d in hol) or 'none'}")
    print("\n" + " ".join(words))


if __name__ == "__main__":
    s, e = (date.fromisoformat(x) for x in sys.argv[1:3]) if len(sys.argv) >= 3 else (date(2026, 8, 1), date(2027, 3, 16))
    main(s, e)
