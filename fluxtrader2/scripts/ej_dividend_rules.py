# Run from fluxtrader2/ (laptop or work VM; standard library only): python3 scripts/ej_dividend_rules.py [chars]
# Decision EJ's sweep (2026-12-24): the exchange's own text on what a stock perpetual does with a DIVIDEND and with a
# contract-size change — fetched once, saved raw beside the other rule files, printed as plain text. Text only: no bar,
# no price, no return. `article` is dk1_rules' (the same call and the same parser as the TradFi FAQ's).
import sys
sys.path.insert(0, "scripts")
from dk1_rules import article
CODES = [("7ced719b5e9a4859a1864c2fe657309f", "faq_dividend_adjustment"),
         ("789d3d23b87a45f2971ae046d73f5f88", "faq_contract_size_adjustment"),
         ("0675298e133640f48aab7e3bb4ae1d38", "faq_commodity_roll")]
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    for code, name in CODES:
        t = article(code, name)
        print(t[:n] if t else f"{name}: NOT FETCHED")
