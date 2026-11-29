"""Decision DE2's sector map (`ft2/sector.py`) on planted names: the rule's order, the resolver's rank, the universe — no price anywhere."""
from pathlib import Path

import pandas as pd

from ft2 import sector as sc

ROOT = Path(__file__).resolve().parents[1]


def test_the_first_sector_in_the_rules_order_wins_and_ecosystem_tags_match_nothing():
    assert sc.sector_of(["Solana Ecosystem", "Meme", "Artificial Intelligence (AI)"]) == ("meme", "Meme")
    assert sc.sector_of(["Smart Contract Platform", "Layer 1 (L1)", "Artificial Intelligence (AI)"])[0] == "ai"          # order, not the list's
    assert sc.sector_of(["Layer 2 (L2)", "Smart Contract Platform", "Arbitrum Ecosystem"])[0] == "l2"
    assert sc.sector_of(["Centralized Exchange (CEX) Token", "Layer 1 (L1)"])[0] == "exchange"
    assert sc.sector_of(["Decentralized Exchange (DEX)", "Layer 1 (L1)"])[0] == "defi" and sc.sector_of(["Index Coop Index"])[0] == "other"       # "dex" is a word, not "index"
    assert sc.sector_of(["Oracle", "Infrastructure"])[0] == "infra" and sc.sector_of(["Gaming (GameFi)"])[0] == "gaming" and sc.sector_of(["Proof of Work (PoW)"])[0] == "payment"
    assert sc.sector_of(["Layer 1 (L1)", "Proof of Work (PoW)"])[0] == "l1"
    assert sc.sector_of(["Solana Ecosystem", "Binance Launchpool", "Alleged SEC Securities"]) == ("other", "") and sc.sector_of(None) == ("other", "") and sc.sector_of([]) == ("other", "")
    assert sc.SECTORS == ("meme", "ai", "gaming", "exchange", "l2", "defi", "infra", "l1", "payment", "other")


def test_the_one_amendment_of_2026_11_29_adds_names_and_leaves_ecosystem_portfolio_and_tokenized_tags_unmatched():
    assert sc.sector_of(["Dog-Themed", "Solana Ecosystem"])[0] == "meme" and sc.sector_of(["BRC-20", "Bitcoin Ecosystem", "Inscriptions"])[0] == "meme"
    assert sc.sector_of(["DeFAI"])[0] == "ai" and sc.sector_of(["Sports", "Fan Token", "Chiliz Ecosystem"])[0] == "gaming" and sc.sector_of(["Gambling (GambleFi)"])[0] == "gaming"
    assert sc.sector_of(["Layer 3 (L3)"])[0] == "l2" and sc.sector_of(["Stablecoin Issuer", "Made in USA"])[0] == "defi" and sc.sector_of(["BTCfi Protocol"])[0] == "defi"
    assert sc.sector_of(["Decentralized Identifier (DID)"])[0] == "infra" and sc.sector_of(["Cybersecurity"])[0] == "infra" and sc.sector_of(["Account Abstraction"])[0] == "infra"
    assert sc.sector_of(["Proof of Stake (PoS)"])[0] == "l1" and sc.sector_of(["Masternodes"])[0] == "payment" and sc.sector_of(["Proof of Work (PoW)"])[0] == "payment"
    for tag in ("Pump.fun Ecosystem", "Virtuals Protocol Ecosystem", "Tokenized Stocks", "Tokenized Assets", "Binance Launchpad", "Governance", "SocialFi", "Coinbase 50 Index",
                "Pantera Capital Portfolio", "Decentralized Science (DeSci)"):
        assert sc.sector_of([tag]) == ("other", ""), tag


def test_the_frozen_map_is_the_file_of_2026_11_29():
    import hashlib
    f = ROOT / "ft2" / "sector_map.csv"
    assert hashlib.md5(f.read_bytes()).hexdigest() == "9510cbdda8243bd5ca18355653527957"       # PLAN P8 "DE2 DONE"; DATA.md `sector_map`; R105's `secrel` inputs read this file
    T = pd.read_csv(f)
    assert len(T) == 684 and set(T["sector"]) <= set(sc.SECTORS) and int((T["sector"] == "other").sum()) == 74


def test_a_shared_ticker_goes_to_the_best_ranked_coin_and_an_unknown_base_stays_unresolved():
    lst = [{"id": "pepe", "symbol": "pepe", "name": "Pepe"}, {"id": "pepe-2", "symbol": "PEPE", "name": "Pepe 2.0"}, {"id": "zzz-coin", "symbol": "zzz", "name": "Z"}, {"id": "aaa-coin", "symbol": "zzz", "name": "A"}]
    ranked = [{"id": "pepe", "market_cap_rank": 25}, {"id": "pepe-2", "market_cap_rank": 900}]
    r = sc.resolve(["PEPE", "ZZZ", "NOPE"], lst, ranked).set_index("base")
    assert r.loc["PEPE", "gecko_id"] == "pepe" and r.loc["PEPE", "rank"] == 25 and r.loc["PEPE", "candidates"] == 2
    assert r.loc["ZZZ", "gecko_id"] == "aaa-coin" and r.loc["ZZZ", "rank"] == sc.UNRANKED and pd.isna(r.loc["NOPE", "gecko_id"]) and r.loc["NOPE", "candidates"] == 0
    T = sc.table(r.reset_index(), {"pepe": {"categories": ["Meme", "Frog-Themed"], "market_data": {"circulating_supply": 4.2e14, "max_supply": 4.2e14, "market_cap": {"usd": 5e9}, "fully_diluted_valuation": {"usd": 5e9}}}}, "2026-11-28").set_index("base")
    assert T.loc["PEPE", "sector"] == "meme" and T.loc["PEPE", "by"] == "Meme" and T.loc["PEPE", "market_cap_usd"] == 5e9 and T.loc["PEPE", "resolved"]
    assert T.loc["ZZZ", "sector"] == "other" and not T.loc["ZZZ", "resolved"] and not T.loc["NOPE", "resolved"]


def test_the_universe_is_every_frozen_lists_symbol_by_base(monkeypatch):
    monkeypatch.chdir(ROOT)                      # the lists are read relative to the project folder; an earlier test may have left another
    U = sc.universe()
    assert U["base"].is_unique and len(U) > 300 and {"ARB", "BTC", "BONK"} <= set(U["base"]) and "1000BONKUSDT" in U.set_index("base").loc["BONK", "symbols"]
