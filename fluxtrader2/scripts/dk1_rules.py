# Run on the work VM from ~/fluxtrader2 (binance.com does not answer from the laptop): python scripts/dk1_rules.py [chars]
# DK1 (i): the exchange's own text on the stock / commodity perpetuals in closed hours — fetched once, saved raw, printed as plain text.
import json, os, re, sys, time, urllib.request, html
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", "clienttype": "web", "lang": "en"}
OUT = "data/raw/external/binance_tradfi_rules"; os.makedirs(OUT, exist_ok=True)
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r: return r.read()
def text_of(node, out):
    if isinstance(node, dict):
        if node.get("node") == "text" or "text" in node and isinstance(node.get("text"), str): out.append(node.get("text", ""))
        for c in node.get("child", []) or []: text_of(c, out)
        if node.get("tag") in ("p", "li", "h1", "h2", "h3", "h4", "tr", "br", "div"): out.append("\n")
        if node.get("tag") in ("td", "th"): out.append(" | ")
    elif isinstance(node, list):
        for c in node: text_of(c, out)
def article(code, name):
    for url in (f"https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode={code}",
                f"https://www.binance.com/bapi/composite/v1/public/cms/article/catalog/detail/query?articleCode={code}"):
        try: raw = get(url)
        except Exception as e: print(name, "ERR", url[-70:], repr(e)[:120]); continue
        open(f"{OUT}/{name}_{time.strftime('%Y%m%d')}.json", "wb").write(raw)
        d = json.loads(raw).get("data") or {}
        if not d: print(name, "no data", url[-60:]); continue
        body = d.get("body") or d.get("content") or ""
        try: out = []; text_of(json.loads(body), out); txt = "".join(out)
        except Exception: txt = re.sub(r"<[^>]+>", " ", body)
        txt = html.unescape(re.sub(r"\n\s*\n+", "\n", txt))
        print("=====", name, "| title:", d.get("title"), "| publishDate:", d.get("publishDate"), "| keys:", [k for k in d if "ate" in k or "ime" in k], "| chars:", len(txt))
        open(f"{OUT}/{name}_{time.strftime('%Y%m%d')}.txt", "w").write(txt)
        return txt
    return None
if __name__ == "__main__":   # `ft2 tradfi confirm` (R110's validity (2)) loads this file for `article` alone
    for code, name in [("fe7dcdf24f1943d98b368f5f9f744398", "faq_tradfi"), ("d29b59c26a914c71b95e864369a6bfb0", "ann_commodity_ewma")]:
        t = article(code, name)
        if t: print(t[: int(sys.argv[1]) if len(sys.argv) > 1 else 14000])
