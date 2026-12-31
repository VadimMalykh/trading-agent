# R133 (PLAN §8, registered 2026-12-31), the "On register" step (c): the venue's own rule pages for `xyz`'s prices in closed hours —
# how the oracle and the mark are formed on a weekend, the funding, the safeguards, the US stock and index market pages, the holiday
# list, the changelog — fetched ONCE and saved raw, a row of the Result. LABEL-FREE: text pages only; no price, bar or book is asked
# for. The pages are TODAY's text: what the rule was on the summer weekends R133 reads is only what the changelog dates.
# Run from fluxtrader2/ in the image (the laptop's Docker reaches docs.trade.xyz):
#     python scripts/r133_hl_rules.py
# The root is refused if it exists: written once.
import hashlib, html, os, re, sys, time, urllib.request, datetime as dt

BASE = "https://docs.trade.xyz"
PAGES = ["/protocol/mechanics/oracle-price", "/protocol/mechanics/mark-price", "/protocol/mechanics/funding", "/protocol/mechanics/market-safeguards",
         "/protocol/mechanics/market-safeguards/discovery-bounds", "/protocol/mechanics/market-safeguards/velocity-band",
         "/protocol/mechanics/market-safeguards/external-price-validation", "/protocol/mechanics/market-safeguards/combined-behavior",
         "/markets/stocks/us", "/markets/equity-indices/us", "/consolidated-resources/specifications-and-schedules",
         "/consolidated-resources/specifications-and-schedules/holiday-closures", "/consolidated-resources/specifications-and-schedules/specification-index",
         "/consolidated-resources/corporate-actions", "/consolidated-resources/changelog"]
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept-Language": "en"}
ROOT = f"data/raw/external/hl_xyz_rules_{dt.datetime.now(dt.timezone.utc):%Y%m%d}"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def text(b: bytes) -> str:
    t = b.decode("utf-8", "replace")
    t = re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"<(p|li|h\d|tr|br|div)[^>]*>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(re.sub(r"[ \t]+", " ", t))
    return re.sub(r"\n\s*\n+", "\n", t)


def main():
    if os.path.exists(ROOT):
        sys.exit(f"{ROOT} exists: fetched once")
    got = []
    for p in PAGES:                                        # every answer in hand BEFORE the root exists
        raw = get(BASE + p)
        try:
            md = get(BASE + p + ".md")                     # the docs' own markdown of the page, where it serves one
        except Exception:                                  # noqa: BLE001
            md = None
        got.append((p, raw, md)); time.sleep(0.3)
    os.makedirs(ROOT)
    lines = []
    for p, raw, md in got:
        name = p.strip("/").replace("/", "__")
        open(f"{ROOT}/{name}.html", "wb").write(raw)
        open(f"{ROOT}/{name}.txt", "w").write(text(raw))
        if md is not None:
            open(f"{ROOT}/{name}.md", "wb").write(md)
        lines.append(f"{hashlib.md5(raw).hexdigest()}  {name}.html  bytes {len(raw)}  md {'-' if md is None else hashlib.md5(md).hexdigest()}")
        print(lines[-1], flush=True)
    open(f"{ROOT}/FETCHED.txt", "w").write(f"fetched {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC from {BASE} by scripts/r133_hl_rules.py (R133, step (c))\n" + "\n".join(lines) + "\n")
    print("saved", len(got), "pages under", ROOT)


if __name__ == "__main__":
    main()
