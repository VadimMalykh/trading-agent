"""Command entry point: `python -m ft2 <subcommand>` (always via scripts/ft2.sh).

Subcommands are added phase by phase (docs/PLAN.md §4).
"""
import argparse
import os
import sys


def cmd_smoke(_args):
    import numpy, pandas, pyarrow, scipy, sklearn, statsmodels, lightgbm  # noqa: F401
    print("fluxtrader2 image ok:",
          f"numpy {numpy.__version__}, pandas {pandas.__version__}, pyarrow {pyarrow.__version__},",
          f"scipy {scipy.__version__}, sklearn {sklearn.__version__},",
          f"statsmodels {statsmodels.__version__}, lightgbm {lightgbm.__version__}")


ARCHIVE_INGEST = {"metrics": "ingest_metrics", "depth": "ingest_depth", "funding_archive": "ingest_funding_archive",
                  "levels": "ingest_levels", "klines": "ingest_klines", "premium": "ingest_premium"}   # levels: the collector ladder, windowed export → data/ladder/


def cmd_ingest(args):
    from . import data
    slices = args.slices or [s for s in data.SLICES if (data.RAW / f"{s}.csv.gz").exists()]
    for s in slices:
        r = getattr(data, ARCHIVE_INGEST[s])(_symbols(args)) if s in ARCHIVE_INGEST else data.ingest(s)
        print(f"{r['slice']:<15} rows_in={r['rows_in']:>11,} dups={r['dups_dropped']:>6,} "
              f"rows_out={r['rows_out']:>11,}  {r['first']} .. {r['last']}", flush=True)


def cmd_inventory(args):
    from . import inventory
    print(inventory.run())


PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
         "DOGEUSDT", "ZECUSDT", "1000PEPEUSDT", "WLDUSDT", "HYPEUSDT"]


def _symbols(args) -> list[str]:
    """--symbols, or --universe wide (exactly ft2.universe.WIDE: the forty chosen by volume before F0 — eight of the twelve are in it,
    the other four are not, by the same rule), or the twelve."""
    u = getattr(args, "universe", None)
    if u == "wide":
        from .universe import WIDE
        return list(WIDE)
    if u == "new":                                            # R34: the 32 of the forty the collector never recorded (WIDE minus the twelve's eight)
        from .universe import NEW
        return list(NEW)
    if u == "both":                                           # R34, described: the twelve and the 32 together (HYPE has no bar before F2's end and drops)
        from .universe import NEW
        return [*PAIRS, *NEW]
    if u == "screen":                                         # R18: every name that is a member of some block (never one of the twelve)
        from .universe import screen_symbols
        return screen_symbols()
    if u == "pre":                                            # R23: the members of the blocks before F1
        from .universe import PRE_MEMBERS_CSV, screen_symbols
        return screen_symbols(PRE_MEMBERS_CSV)
    if u == "f34":                                            # R25: the members of F3+F4's blocks
        from .universe import F34_MEMBERS_CSV, screen_symbols
        return screen_symbols(F34_MEMBERS_CSV)
    if u == "f5":                                             # decision CO1: the members of F5's blocks
        from .universe import F5_MEMBERS_CSV, screen_symbols
        return screen_symbols(F5_MEMBERS_CSV)
    if u == "launch":                                         # R28: the contracts launched in F1+F2 (frozen from Binance's announcements)
        from .listing import launch_symbols
        return launch_symbols()
    if u == "launch34":                                       # R29: the contracts launched in F3+F4
        from .listing import LAUNCHES34_CSV, launch_symbols
        return launch_symbols(LAUNCHES34_CSV)
    if u == "all":                                            # the archive slices are rewritten whole: ingest every name they have ever held
        from .listing import LAUNCHES34_CSV, LAUNCHES_CSV, launch_symbols
        from .universe import F34_MEMBERS_CSV, PRE_MEMBERS_CSV, WIDE, screen_symbols
        more = [x for f in (PRE_MEMBERS_CSV, F34_MEMBERS_CSV) if f.exists() for x in screen_symbols(f)]
        return list(dict.fromkeys([*PAIRS, *WIDE, *screen_symbols(), *more, *(launch_symbols() if LAUNCHES_CSV.exists() else []), *(launch_symbols(LAUNCHES34_CSV) if LAUNCHES34_CSV.exists() else [])]))
    return args.symbols or PAIRS


def cmd_archive(args):
    from . import archive
    archive.main(args.kinds, _symbols(args), args.start, args.end, monthly=args.monthly)


def cmd_index(args):
    from . import index
    index.main(args.action, args.source, args.start, args.end, args.symbols, args.workers)


def cmd_etf(args):
    from . import etf
    etf.main(args.action, args.no_wayback, args.hours, args.per_hour, args.cached)


def cmd_dvol(args):
    from . import dvol
    dvol.main(args.action, args.currencies, args.start)


def cmd_coinbase(args):
    from . import coinbase
    coinbase.main(args.action, args.start, args.end, args.products, args.universe, args.listed_only)


def cmd_krw(args):
    from . import krw
    krw.main(args.action, args.venue, args.start, args.end, args.markets, args.listed_only)


def cmd_spot(args):
    from . import spot
    spot.main(args.action, args.start, args.end, args.symbols, args.listed_only)


def cmd_supply(args):
    from . import supply
    supply.main(args.action)


def cmd_refitdata(args):
    from . import refitdata
    refitdata.main(args.action)


def cmd_refit(args):
    if args.action == "forward":
        from . import refitfwd
        refitfwd.forward(args.fc105, args.fc89, args.fc98)
        return
    from . import refitdev
    refitdev.main(args.action, args.only)


def cmd_sector(args):
    from . import sector
    sector.main(args.action)


def cmd_tradfi(args):
    from . import tradfi
    tradfi.main(args.action)


def cmd_wkpaper(args):
    from . import wkpaper
    wkpaper.main(args)


def cmd_daypart(args):
    from . import daypart
    daypart.main(args.action)


def cmd_quotefill(args):
    from . import quotefill
    quotefill.main(args.action, args.workers, args.limit)


def cmd_deepbid(args):
    from . import deepbid
    deepbid.main(args.action)


def cmd_wiki(args):
    from . import wiki
    wiki.main(args.action, args.start, args.end)


def cmd_mix(args):
    from . import mix
    mix.main(args.action, args.symbols)


def cmd_krlist(args):
    from . import krlist
    krlist.main(args.action, fetch=args.fetch)


def cmd_fundfreq(args):
    from . import fundfreq
    fundfreq.main(args.action, fetch=args.fetch)


def cmd_upgrades(args):
    from . import upgrades
    upgrades.main(args.action, fetch=args.fetch, tags=tuple(args.tags))


def cmd_delist(args):
    from . import delist
    delist.main(args.action)


def cmd_roll(args):
    from . import roll
    roll.main(args.action)


def cmd_okxwk(args):
    from . import okxwk
    okxwk.main(args.action)


def cmd_okxf6(args):
    from . import okxf6
    okxf6.main(args.action)


def cmd_hlwk(args):
    from . import hlwk
    hlwk.main(args.action)


def cmd_pm(args):
    from . import pm
    pm.main(args.action)


def cmd_notices(args):
    from . import notices
    notices.main(args.action, fetch=args.fetch, tags=tuple(args.tags))


def cmd_noticeevent(args):
    from . import noticeevent
    noticeevent.main(args.action, args.name, tag=args.tag)


def cmd_govlist(args):
    from . import govlist
    govlist.main(args.action, fetch=args.fetch, tags=tuple(args.tags), flag=args.flag)


def cmd_cexflow(args):
    from . import cexflow
    cexflow.main(args.action, fetch_=args.fetch, tags=tuple(args.tags), flag=args.flag)


def cmd_hl(args):
    from . import hl
    hl.main(args.action, args.start, args.end, args.symbols)


def cmd_magvol(args):
    from . import magvol
    print(magvol.run(args.holds, args.names, args.name))
    print(f"wrote {magvol.OUT / args.name}/")


def cmd_straddle(args):
    from . import straddle
    straddle.main(args.action, args.currencies, args.start, args.end)


def cmd_varbook(args):
    from . import varbook
    varbook.main(args.name)


def cmd_varmonth(args):
    from . import varmonth
    varmonth.main(args.action, args.currencies, args.end, args.name)


def cmd_magvolq(args):
    from . import magvolq
    magvolq.main(args.name)


def cmd_optsrc(args):
    from . import optsrc
    optsrc.main(args.action, args.sources)


def cmd_events(args):
    from . import events
    events.main(args.action, PAIRS, args.source, args.cached, args.reverse)


def cmd_listing(args):
    from . import listing
    listing.main(args.action, args.folds, args.name, args.registration)


def cmd_krevent(args):
    from . import krevent
    krevent.main(args.action, args.name, args.registration, args.reexecute)


def cmd_upgevent(args):
    from . import upgevent
    upgevent.main(args.action, args.name, args.reexecute)


def cmd_govevent(args):
    from . import govevent
    govevent.main(args.action, args.name)


def cmd_cexevent(args):
    from . import cexevent
    cexevent.main(args.action, args.name)


def cmd_fundep(args):
    from . import fundep
    fundep.main(args.action, threshold=args.threshold)


def cmd_fundevent(args):
    from . import fundevent
    fundevent.main(args.action, args.name, args.registration, args.reexecute)


def cmd_universe(args):
    from . import universe
    if args.screen:
        return universe.screen_select(args.folds, args.n or universe.SCREEN_K, pre=args.pre)
    if args.hindsight:
        return universe.hindsight_select()
    universe.select(args.n or universe.SELECT_N)


def cmd_membersbook(args):
    from . import membersbook
    print(membersbook.read(args.run, args.draws))
    print(f"wrote {membersbook.OUT / args.run}/")


def cmd_screen(args):
    from . import screen
    from .universe import HINDSIGHT_CSV
    print(screen.read(args.run, args.reference, args.draws, hindsight=HINDSIGHT_CSV if args.hindsight else None))
    print(f"wrote {screen.OUT / (args.run + screen.HINDSIGHT_SUFFIX * args.hindsight)}/")


def cmd_audit(args):
    from . import audit
    if args.pool:                                             # R24: several `oibook` runs read as one book; --confirm (R25): the confirmation's gate
        print(audit.pool([args.run, *args.more], args.name, confirm=args.confirm, beside=args.beside))
        return print(f"wrote {audit.bt.OUT / args.name}/")
    if args.book:                                             # R21: the validity of an `oibook` run, read before its money
        v = audit.book_check(args.run)
        return print(f"book check {v['status']}: {v}")
    if args.family == "flow":                                 # R37: the forced-flow signature at 1h and 4h, R26's frame, the twelve beside the members
        from . import audit_flow
        print(audit_flow.run(args.run, pairs=PAIRS, twelve=args.twelve, jobs=args.jobs))
        return print(f"wrote {audit_flow.OUT / (args.run + '_flow')}/")
    if args.family == "settle":                               # R41: the funding settlement as a scheduled per-name event, R37's frame
        from . import audit_settle
        print(audit_settle.run(args.run, pairs=PAIRS, twelve=args.twelve, jobs=args.jobs))
        return print(f"wrote {audit_settle.OUT / (args.run + '_settle')}/")
    if args.family in ("index", "etf"):                       # R26 / R27: the US index / the ETF flows as per-name information, the shift null, the twelve beside the members
        from . import audit_index
        print(audit_index.run(args.run, pairs=PAIRS, twelve=args.twelve, jobs=args.jobs, family=args.family))
        return print(f"wrote {audit_index.OUT / (args.run + '_' + args.family)}/" + (f" and {audit_index.OUT / ('twelve_' + args.family)}/" if args.twelve else ""))
    print(audit.run(args.run, args.draws))
    print(f"wrote {audit.OUT / args.run}/")


def cmd_pool(args):
    from . import pool
    print(pool.pool(args.runs, exec_=args.exec, draws=args.draws, seed=args.seed, name=args.name, split=args.split, taker_bps=args.taker_bps, maker_bps=args.maker_bps))


def cmd_allbook(args):
    from . import allbook
    allbook.main(args.action, args.name)



def cmd_f5data(args):
    from . import f5data
    f5data.main(args.action)


def cmd_f6(args):
    from . import f6
    f6.main(args.action, args.rest)


def cmd_pooled(args):
    from . import pooled
    pooled.main(args.action)


def cmd_queuefill(args):
    from . import queuefill
    queuefill.main(args.action, args.book)


def cmd_predata(args):
    from . import predata
    predata.main(args.action)


def cmd_next60(args):
    from . import next60
    next60.main(args.action)


def cmd_cxcost(args):
    from . import cxcost
    cxcost.main(args.action)


def cmd_cycost(args):
    from . import cycost
    cycost.main(args.action)


def cmd_dacost(args):
    from . import dacost
    dacost.main(args.action)


def cmd_histbook(args):
    from . import histbook
    histbook.main(args.action)


def cmd_trainspan(args):
    from . import trainspan
    trainspan.main(args.action)


def cmd_hedgebuy(args):
    from . import hedgebuy
    hedgebuy.main(args.action)


def cmd_histmaker(args):
    from . import histmaker
    histmaker.main(args.action, args.sample, args.workers)


def cmd_next60data(args):
    from . import next60data
    next60data.main(args.action, args.seg)


def cmd_third60data(args):
    from . import third60data
    third60data.main(args.action, args.seg)


def cmd_thirdbook(args):
    from . import thirdbook
    thirdbook.main(args.action)


def cmd_squeeze(args):
    from . import squeeze
    squeeze.main(args.action)


def cmd_allgbm(args):
    from . import allgbm
    if args.action == "cover":                                # the features' cover on F3+F4's members — no forecast, no IC (before a registration on them)
        import pandas as pd
        from . import folds
        from .universe import F34_MEMBERS_CSV
        if args.folds == ["F5"]:                              # decision CO1: the features-only cover of F5's members, before R89 is written
            from .universe import F5_COINS_CSV, F5_MEMBERS_CSV
            name = args.name or ("cover_f5_coins" if args.coins else "cover_f5")
            allgbm.cover(name, F5_COINS_CSV if args.coins else F5_MEMBERS_CSV, ("F5",), folds.bounds("F5")[1], allgbm.F5_START, allgbm.F5_GRIDS)
            return print(f"wrote {allgbm.OUT / name}/")
        if args.folds == ["PRE"]:                             # decision CU1: the features-only cover of the members before F1 (R23's frozen list), before R97 is written
            from .universe import PRE_END, PRE_MEMBERS_CSV
            name = args.name or "cover_pre"
            allgbm.cover(name, PRE_MEMBERS_CSV, (), PRE_END, allgbm.PRE_START, allgbm.PRE_GRIDS, span=allgbm.PRE_SPAN)
            return print(f"wrote {allgbm.OUT / name}/")
        if args.folds not in (None, ["F3", "F4"]):
            raise SystemExit("allgbm cover: --folds F3 F4 (default), F5 or PRE")
        allgbm.cover(args.name or "cover_f34", F34_MEMBERS_CSV, ("F3", "F4"), folds.bounds("F4")[1], pd.Timestamp("2024-03-01", tz="UTC"), pd.Timestamp("2024-06-01", tz="UTC"))
        return print(f"wrote {allgbm.OUT / (args.name or 'cover_f34')}/")
    if args.action == "refit":                                # R98: the same trees fitted once on F1 … F5's member cells (guarded; no statistic of the fit)
        allgbm.refit(args.name or allgbm.NAME98)
        return
    if args.action == "confirmpre":                           # R97: the frozen trees' file, once, on the members before F1 (guarded), then R91's rule as a taker
        allgbm.confirm_pre(args.name or allgbm.NAME97)
        return
    if args.action == "confirm5":                             # R89: the frozen trees (R88's described fit), scored once on F5's coin members (guarded)
        allgbm.confirm5(args.name or allgbm.NAME89)
        return print(f"wrote {allgbm.OUT / (args.name or allgbm.NAME89)}/")
    if args.action == "confirm":                              # R88: the frozen ridge, fitted on F1+F2's members, scored once on F3+F4's (guarded)
        allgbm.confirm(args.name or allgbm.NAME88)
        return print(f"wrote {allgbm.OUT / (args.name or allgbm.NAME88)}/")
    allgbm.run(args.name or allgbm.NAME, jobs=int(os.environ.get("FT2_JOBS", "4")))
    print(f"wrote {allgbm.OUT / (args.name or allgbm.NAME)}/")


def cmd_horizon(args):
    from . import horizon
    if args.rev1w:                                            # R57: the weekly reversal on the members, one shot on F3+F4 (the F1+F2 reference with --folds F1 F2)
        from . import folds
        from .universe import F34_MEMBERS_CSV, screen_symbols
        fold_names = tuple(args.folds or ("F3", "F4"))
        members = F34_MEMBERS_CSV if fold_names == ("F3", "F4") else None
        out_name = args.name or ("rev1w_f" + "".join(f[1:] for f in fold_names))
        print(horizon.run_mom(screen_symbols(members), horizon.REV_HOLDS, horizon.REV_REFS, name=out_name, members=members, end=folds.bounds(fold_names[-1])[1],
                              fold_names=fold_names, family=horizon.REV_FAMILY, described={}, window_days=horizon.REV_WINDOW_DAYS, sign=horizon.REV_SIGN,
                              registration=args.registration, strategy="horizon --rev1w", jobs=int(os.environ.get("FT2_JOBS", "4"))))
        return print(f"wrote {horizon.OUT / out_name}/")
    if args.vol:                                              # R86: the volatility sort at a month on the members' own cells (R43's frame, the sign negative)
        from .universe import screen_symbols
        out_name = args.name or horizon.VOL_NAME
        print(horizon.run_mom(screen_symbols(), args.holds or horizon.MOM_HOLDS, name=out_name, family=horizon.VOL_FAMILY, described=horizon.VOL_DESCRIBED,
                              window_days=horizon.VOL_WINDOW_DAYS, sign=horizon.VOL_SIGN, registration=horizon.VOL_REG, strategy="horizon --vol",
                              signal_fn=horizon.vol_signals, what="trailing volatility", jobs=int(os.environ.get("FT2_JOBS", "4"))))
        return print(f"wrote {horizon.OUT / out_name}/")
    if args.mom:                                              # R43: the slow cross-section on the members' own cells
        from .universe import screen_symbols
        out_name = args.name or horizon.MOM_NAME
        print(horizon.run_mom(screen_symbols(), args.holds or horizon.MOM_HOLDS, name=out_name, jobs=int(os.environ.get("FT2_JOBS", "4"))))
        return print(f"wrote {horizon.OUT / out_name}/")
    if args.book:                                             # R35: the slow book at a longer hold, on the names whose book is in hand
        args.universe = args.universe or "both"
        out_name = args.name or f"book_{args.universe}"
        print(horizon.run_book(_symbols(args), args.holds or horizon.BOOK_HOLDS, universe=args.universe, name=out_name, twelve=list(PAIRS),
                               jobs=int(os.environ.get("FT2_JOBS", "4"))))
        return print(f"wrote {horizon.OUT / out_name}/")
    if args.pre:                                              # R23: the months before F1, cells from the frozen members
        print(horizon.run_pre(args.holds or horizon.PRE_HOLDS, name=args.name or horizon.PRE, reexecute=args.reexecute))
        return print(f"wrote {horizon.OUT / (args.name or horizon.PRE)}/")
    if not args.run:
        raise SystemExit("horizon: name the run, or --pre")
    print(horizon.run(args.run, args.holds or horizon.HOLDS, name=args.name))
    print(f"wrote {horizon.OUT / (args.name or args.run)}/")


def cmd_costwide(args):
    from . import cost
    import pandas as pd
    print(cost.wide([s for s in _symbols(args) if s not in PAIRS], pd.Timestamp(args.start, tz="UTC"), coef=cost.CY1_COEF if cost.CY1_COEF.exists() else None))


def cmd_tape(args):
    from . import tape
    tape.run(args.symbols or PAIRS, args.start, args.end, workers=args.workers, keep_zip=args.keep_zip)


def cmd_makercost(args):
    from . import makercost
    makercost.run(args.start, args.end, args.symbols or PAIRS, name=args.name)


def cmd_cost(args):
    from . import cost
    print(cost.run(args.taker_bps, args.maker_bps, args.fee_source, args.symbols or PAIRS))


def cmd_costpre(args):
    from . import cost
    print(cost.prehistory(args.symbols or PAIRS))


def coinbase_mult() -> dict[str, float]:
    """The members' contract multiples (1000× / 1M×) for the premium, from the Coinbase universe table."""
    from . import coinbase
    return coinbase.universe("members")["mult"]


def cmd_ceiling(args):
    from . import ceiling, market
    if args.target == "pairs" and args.family == "coinbase":     # R60: the Coinbase spot premium per name, P2's frame
        from . import cb_ext
        if args.folds or (args.universe and args.universe != "members"):
            raise SystemExit("--family coinbase reads P2's cells, F1+F2 — on the twelve, or with --universe members on the screener's members (R62); --folds is for --target basket")
        if args.universe == "members":                            # R62: the breadth step on the screener's F1+F2 members
            cb_ext.run_members(args.taker_bps, args.maker_bps, args.fee_source, list(PAIRS), args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")),
                               mult=coinbase_mult())
            return print(f"wrote {cb_ext.MEMBERS_OUT_MD} and {cb_ext.MEMBERS_OUT_DIR}/")
        cb_ext.run(args.taker_bps, args.maker_bps, args.fee_source, args.symbols or PAIRS, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")))
        return print(f"wrote {cb_ext.OUT_MD} and {cb_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "spot":         # R68: Binance's own spot flow per member at 1d — R62's screen on the trailing-day taker-buy share and spot/perp ratio
        from . import spot_ext
        if args.folds or args.universe != "members":
            raise SystemExit("--family spot reads P2's cells, F1+F2, with --universe members only (R68)")
        spot_ext.run_r68(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {spot_ext.OUT_MD} and {spot_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "mix":          # R73: the participant mix at 1d — R62's screen on the trailing-day trade count and mean trade size of the perpetual and spot together
        from . import mix_ext
        if args.folds or args.universe not in ("members", "members_f34"):
            raise SystemExit("--family mix reads P2's cells, F1+F2, with --universe members (R73); --universe members_f34 is R74's confirmation read on F3+F4's members")
        if args.universe == "members_f34":                        # R74: the count cell confirmed once on F3+F4's members (the guard rows, R73's rows reproduced first)
            mix_ext.run_r74(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")))
            return print(f"wrote {mix_ext.R74_OUT_MD} and {mix_ext.R74_OUT_DIR}/")
        mix_ext.run_r73(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {mix_ext.OUT_MD} and {mix_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "wiki":         # R72: the attention screen at 1d — R62's screen on the deviation of Wikipedia pageviews from their month, the members with a strict article
        from . import wiki_ext
        if args.folds or args.universe != "members":
            raise SystemExit("--family wiki reads P2's cells, F1+F2, with --universe members only (R72)")
        wiki_ext.run_r72(args.taker_bps, args.maker_bps, args.fee_source, list(PAIRS), args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {wiki_ext.OUT_MD} and {wiki_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "hl":           # R69: the cross-venue lean at 1d — R62's screen on Hyperliquid's trailing-day premium minus Binance's, against its month
        from . import hl_ext
        if args.folds or args.universe != "members":
            raise SystemExit("--family hl reads P2's cells, F1+F2 from 2023-08-01, with --universe members only (R69)")
        hl_ext.run_r69(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {hl_ext.OUT_MD} and {hl_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "krw":          # R64: the Korean premium at breadth — R62's screen on Bithumb's BTC-relative premium
        from . import cb_ext
        if args.folds or args.universe != "members":
            raise SystemExit("--family krw reads P2's cells, F1+F2, with --universe members only (R64)")
        cb_ext.run_r64(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {cb_ext.R64_OUT_MD} and {cb_ext.R64_OUT_DIR}/")
    if args.target == "pairs" and args.family == "hold":         # R67: cbprem_dev at a 3- and 7-day hold on the members — R62's frame, the holds appended
        from . import hold_ext
        if args.folds or args.universe != "members":
            raise SystemExit("--family hold reads P2's cells, F1+F2, with --universe members only (R67)")
        hold_ext.run_r67(args.taker_bps, args.maker_bps, args.fee_source, list(PAIRS), args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {hold_ext.OUT_MD} and {hold_ext.OUT_DIR}/")
    if args.target == "pairs" and args.family == "score":        # R65: two under-bar facts as one rank score on the members — R62's frame
        from . import score_ext
        if args.folds or args.universe not in ("members", "members_f34"):
            raise SystemExit("--family score reads P2's cells, F1+F2, with --universe members (R65); --universe members_f34 is R66's confirmation read on F3+F4's members")
        if args.universe == "members_f34":                        # R66: the score confirmed once on F3+F4's members (the guard row, R65's rows reproduced first)
            score_ext.run_r66(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
            return print(f"wrote {score_ext.R66_OUT_MD} and {score_ext.R66_OUT_DIR}/")
        score_ext.run_r65(args.taker_bps, args.maker_bps, args.fee_source, args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")), mult=coinbase_mult())
        return print(f"wrote {score_ext.R65_OUT_MD} and {score_ext.R65_OUT_DIR}/")
    if args.target == "pairs" and args.family == "depth":        # R33: the ±1 % imbalance demeaned by its trailing month, P2's frame
        from . import book_ext
        if args.folds:
            raise SystemExit("--family depth reads P2's cells, F1+F2; --folds is for --target basket")
        book_ext.run(args.taker_bps, args.maker_bps, args.fee_source, _symbols(args), args.draws, jobs=int(os.environ.get("FT2_JOBS", "1")),
                     universe=args.universe, twelve=list(PAIRS))
        return print("wrote {} and {}/".format(*book_ext.out_paths(args.universe)))
    if args.target == "basket" and args.family in ("index", "etf"):   # R30: the index / the ETF flows as market-direction and sizing information
        from . import market_ext
        market_ext.run(args.family, args.taker_bps, args.maker_bps, args.fee_source, args.symbols or PAIRS, args.folds, args.draws)
        return print("wrote {} and {}/".format(*market_ext.out_paths(args.family)))
    if args.family:
        raise SystemExit("--family index|etf is for --target basket; --family depth|coinbase for --target pairs")
    if args.target == "basket":
        market.run(args.taker_bps, args.maker_bps, args.fee_source, args.symbols or PAIRS, args.folds, args.draws)
        return print(f"wrote {market.OUT_MD} and {market.OUT_DIR}/")
    if args.folds:
        raise SystemExit("--folds is for --target basket; the pair audit reads F1+F2")
    ceiling.run(args.taker_bps, args.maker_bps, args.fee_source, args.symbols or PAIRS, args.items, args.draws)
    print(f"wrote {ceiling.OUT_MD if not args.items else 'output/ceiling*.md'} and {ceiling.OUT_DIR}/")


def cmd_serve(args):
    from . import serve
    serve.main(args)


def _param(s: str):
    k, v = s.split("=", 1)
    for cast in (int, float):
        try:
            return k, cast(v)
        except ValueError:
            pass
    return k, v


def cmd_backtest(args):
    from . import backtest
    syms = _symbols(args)
    if args.strategy in ("transferbook", "membersbook"):      # the twelve first, in their fixed order; then the members (R18: trained on; R53: scored only)
        syms = [*PAIRS, *(s for s in syms if s not in PAIRS)]
    r = backtest.run(backtest.get_strategy(args.strategy, dict(args.param or [])), syms, args.folds, args.execs, args.draws,
                     args.taker_bps, args.maker_bps, args.latency, args.refit_days, args.registration, args.name, args.seed, args.cost_mult, args.reexecute)
    print((r["dir"] / "report.md").read_text())
    print(f"wrote {r['dir']}/")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ft2")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke", help="import every dependency and print versions")
    i = sub.add_parser("ingest", help="raw csv.gz -> parquet (all present collector slices, or the named ones; "
                                      "archive slices metrics/depth/funding_archive by name)")
    i.add_argument("slices", nargs="*")
    i.add_argument("--symbols", nargs="*", help="archive slices only: which pairs (default the twelve)")
    i.add_argument("--universe", choices=["wide", "new", "screen", "pre", "f34", "f5", "launch", "launch34", "all"], help="archive slices only: ft2.universe.WIDE (R10), the screener's members (R18), or all = the twelve + both")
    sub.add_parser("inventory", help="integrity report over data/*.parquet -> output/inventory.md")
    a = sub.add_parser("archive", help="fetch Binance public-archive files into data/raw/external/binance/")
    a.add_argument("kinds", nargs="+", help="bookDepth metrics aggTrades fundingRate klines/1m …")
    a.add_argument("--symbols", nargs="*")
    a.add_argument("--start", default="2023-01-01")
    a.add_argument("--end", default=None, help="inclusive; default: two days ago")
    a.add_argument("--monthly", action="store_true", help="klines/<interval>: the archive's monthly files for the months of [start, end] instead of daily ones")
    a.add_argument("--universe", choices=["wide", "new", "screen", "pre", "f34", "f5", "launch", "launch34", "all"])
    u = sub.add_parser("universe", help="R10: rank every USDT perpetual the archive lists by median daily quote volume over the four months before F0 → output/universe_wide.md; "
                                        "--screen (R18): the members per block and what a screener could rank them by → output/universe_screen.md")
    u.add_argument("--n", type=int, default=None, help="default 40; with --screen 60 a block")
    u.add_argument("--screen", action="store_true")
    u.add_argument("--pre", action="store_true", help="--screen only (R23): the 30-day blocks of 2021-12-10 → 2023-04-23 instead of the folds' → output/universe_screen_pre.md")
    u.add_argument("--hindsight", action="store_true", help="R19: each member's median daily quote volume over 2026-01 → 2026-08 → output/universe_hindsight.md")
    u.add_argument("--folds", nargs="*", default=["F1", "F2"], help="--screen: the folds whose blocks get a membership")
    cw = sub.add_parser("costwide", help="R10: spread + impact for pairs without a tape (one pooled candle proxy fitted on the twelve) → data/cost_daily_wide.parquet, output/cost_wide.md")
    cw.add_argument("--symbols", nargs="*")
    cw.add_argument("--universe", choices=["wide", "new", "screen", "pre", "f34", "f5", "launch", "launch34", "all"])
    cw.add_argument("--start", default="2023-01-01")
    mc = sub.add_parser("makercost", help="R39: the maker cost at the trade level — a resting order at the touch, last in its queue, filled FIFO by the archive's trades → output/makercost/<start>_<end>/ (see ft2/makercost.py)")
    mc.add_argument("--start", required=True, help="first day (UTC)")
    mc.add_argument("--end", required=True, help="last day, inclusive")
    mc.add_argument("--symbols", nargs="*")
    mc.add_argument("--name", help="output directory under output/makercost/ (default <start>_<end>)")
    t = sub.add_parser("tape", help="P1: stream archive aggTrades into data/tape/<symbol>.parquet (per-minute summary); zips are not kept")
    t.add_argument("--symbols", nargs="*")
    t.add_argument("--start", default="2023-01-01")
    t.add_argument("--end", default=None, help="inclusive; default: two days ago")
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--keep-zip", action="store_true", help="keep the raw zips (only for a short validation window)")
    c = sub.add_parser("cost", help="P1: price the trade → output/cost.md, data/cost_daily.parquet, data/cost_table.parquet "
                                    "(see ft2/cost.py)")
    c.add_argument("--taker-bps", type=float, default=5.0, help="per side; default: the account's measured rate (VIP 0)")
    c.add_argument("--maker-bps", type=float, default=2.0)
    c.add_argument("--fee-source", default="account read 2026-09-20 (GET /fapi/v1/commissionRate): VIP 0, 0.020 % maker / 0.050 % taker; "
                                           "BNB fee-burn on but no BNB in the futures wallet, so no discount")
    c.add_argument("--symbols", nargs="*")
    cp = sub.add_parser("costpre", help="P5: spread + impact for the days before the tape (candle proxy) → data/cost_daily_pre.parquet, output/cost_pre.md")
    cp.add_argument("--symbols", nargs="*")
    g = sub.add_parser("ceiling", help="P2: the ceiling audit on F1+F2 → output/ceiling.md, output/ceiling/ (see ft2/ceiling.py)")
    for a_ in c._actions:                      # the same fee inputs as `cost`, so both are priced alike
        if a_.dest in ("taker_bps", "maker_bps", "fee_source"):
            g.add_argument(*a_.option_strings, type=a_.type, default=a_.default)
    g.add_argument("--symbols", nargs="*")
    g.add_argument("--items", nargs="*", choices=["7", "1", "2", "3", "6", "4", "5"],
                   help="PLAN P2 item numbers; default all, → output/ceiling.md; a partial run → output/ceiling_items_<…>.md")
    g.add_argument("--draws", type=int, default=200, help="#4: label shuffles per scheme")
    g.add_argument("--target", choices=["pairs", "basket"], default="pairs",
                   help="basket: P5's audit of the market factor, per year → output/market.md (see ft2/market.py)")
    g.add_argument("--folds", nargs="*", help="--target basket only: exploration folds to read (default FP F0 F1 F2)")
    g.add_argument("--family", choices=["index", "etf", "depth", "coinbase", "krw", "score", "hold", "spot", "hl", "wiki", "mix"], default=None,
                   help="--target basket (R30): `index` — the Nasdaq 100's moves, the basket's lag behind it, open/closed and its volatility → output/market_index.md; "
                        "`etf` — the spot-ETF flows, F2 only → output/market_etf.md (see ft2/market_ext.py). --target pairs (R33): `depth` — the ±1 % book "
                        "imbalance demeaned by its trailing month, P2's cells → output/ceiling_depth.md (see ft2/book_ext.py); (R60): `coinbase` — the Coinbase spot "
                        "premium per name, its deviation from its trailing month and its 24-h change, P2's cells → output/ceiling_coinbase.md (see ft2/cb_ext.py)")
    g.add_argument("--universe", choices=["new", "both", "members", "members_f34"], default=None, help="--family depth (R34): `new` — the 32 of R10's forty outside the twelve (ft2.universe.NEW) → output/ceiling_depth_new.md; `both` — the twelve and the 32 pooled, a described row → output/ceiling_depth_both.md. --family coinbase (R62): `members` — the screener's F1+F2 members kept by ft2/cb_members_r62.csv → output/ceiling_coinbase_members.md; --family krw (R64): `members` — the same on Bithumb's BTC-relative premium, kept by ft2/krw_members_r64.csv → output/ceiling_krw_members.md; --family score (R65): `members` — cbprem_dev and −bx_1h after a BTC fall as one rank score on R62's frame → output/ceiling_score_members.md; `members_f34` — R66: the score confirmed once on F3+F4's members (the guard row) → output/ceiling_score_members_f34.md (see ft2/score_ext.py); --family hold (R67): `members` — cbprem_dev at a 3- and 7-day hold on the members, R62's frame → output/ceiling_hold_members.md (see ft2/hold_ext.py); --family spot (R68): `members` — Binance's own spot flow per member at 1d (the trailing-day taker-buy share and spot/perp ratio against their month), R62's frame, kept by ft2/spot_members_r68.csv → output/ceiling_spot_members.md (see ft2/spot_ext.py); --family hl (R69): `members` — the cross-venue lean at 1d, Hyperliquid's trailing-day premium minus Binance's against its month, kept by ft2/hl_members_r69.csv → output/ceiling_hl_members.md (see ft2/hl_ext.py); --family mix (R73): `members` — the participant mix at 1d (the trailing-day trade count and mean trade size of the perpetual and spot together against their month), kept by ft2/spot_members_r68.csv → output/ceiling_mix_members.md; `members_f34` — R74: the count cell confirmed once on F3+F4's members (the guard rows) → output/ceiling_mix_members_f34.md (see ft2/mix_ext.py); --family wiki (R72): `members` — the attention screen at 1d, the deviation of the article's Wikipedia pageviews from their trailing month on the F1+F2 members with a STRICT article (ft2/wiki_articles.csv × ft2/screen_members.csv), read at the known-at stamp → output/ceiling_wiki_members.md (see ft2/wiki_ext.py)")
    b = sub.add_parser("backtest", help="P3: a strategy through the harness → output/backtest/<name>/ (see ft2/backtest.py)")
    b.add_argument("strategy", help="a name in backtest.STRATEGIES / rules.STRATEGIES, e.g. coin")
    b.add_argument("--param", nargs="*", type=_param, metavar="K=V", help="the strategy's constructor arguments")
    b.add_argument("--folds", nargs="*", default=["F1", "F2"], help="a confirmation fold (F3–F5) needs --registration")
    b.add_argument("--registration", help="R<n>: the PLAN §8 block this read belongs to")
    b.add_argument("--execs", nargs="*", default=["taker", "maker", "maker_ev"], choices=["taker", "maker", "maker_ev", "maker_trade"], help="maker_trade (R40): the maker priced from R39's trade-level constants per name — named by a registration, not a default")
    b.add_argument("--draws", type=int, default=200, help="noise floor: label shuffles")
    b.add_argument("--latency", type=int, default=1, help="bars between the decision and the execution price")
    b.add_argument("--refit-days", type=int, default=30)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--cost-mult", type=float, default=1.0, help="sensitivity: multiply spread + impact (not fees) by this")
    b.add_argument("--name", help="output directory under output/backtest/ (default: the strategy's name)")
    b.add_argument("--reexecute", metavar="TAG", help="a registered read made again after a defect in the measurement (PLAN §3): only of folds --registration "
                                                       "has read, logged as R<n>/TAG beside the first read")
    for a_ in c._actions:
        if a_.dest in ("taker_bps", "maker_bps"):
            b.add_argument(*a_.option_strings, type=a_.type, default=a_.default)
    b.add_argument("--symbols", nargs="*")
    b.add_argument("--universe", choices=["wide", "screen", "pre", "f34", "f5"], help="ft2.universe.WIDE, the forty of R10, or the screener's members (R18), instead of the twelve")
    sc = sub.add_parser("screen", help="P8 (R18): the screener read of a `transferbook` run → output/screen/<run>/screen.md (see ft2/screen.py)")
    sc.add_argument("run", help="the run's directory name under output/backtest/")
    sc.add_argument("--reference", default=None, help="the run whose forecasts the training names must reproduce (default: R13 B's)")
    sc.add_argument("--draws", type=int, default=200)
    sc.add_argument("--hindsight", action="store_true", help="R19: read the one hindsight screen (ft2/screen_hindsight.csv) instead of R18's four → output/screen/<run>_hindsight/")
    mb = sub.add_parser("membersbook", help="P8 (R53): the read of a `membersbook` run — the members' own ridge held out among them, the twelve by the full model → output/membersbook/<run>/read.md (see ft2/membersbook.py)")
    mb.add_argument("run", help="the run's directory name under output/backtest/")
    mb.add_argument("--draws", type=int, default=200, help="the flip null of the split books")
    au = sub.add_parser("audit", help="P8 (R20): what funding, premium, open interest, long/short ratios and taker flow say about a member's next day, on the cells of a "
                                      "`transferbook` run → output/audit/<run>/audit.md (see ft2/audit.py)")
    au.add_argument("run", help="the run's directory name under output/backtest/")
    au.add_argument("more", nargs="*", help="--pool: the other runs")
    au.add_argument("--name", default="r24_pool", help="--pool: the output directory under output/backtest/")
    au.add_argument("--confirm", action="store_true", help="--pool (R25): the confirmation's gate, and R24's saved fills pooled beside it (described)")
    au.add_argument("--pool", action="store_true", help="R24: read the named `oibook` runs as one book → output/backtest/r24_pool/pool.md")
    au.add_argument("--beside", nargs="*", help="--pool --confirm: the exploration runs pooled beside the confirmation's (default: R24's two as first read)")
    au.add_argument("--draws", type=int, default=200)
    au.add_argument("--book", action="store_true", help="R21: check an `oibook` run's decisions (hourly grid, members only, whole dollar-neutral units) → <run>/book_check.json")
    au.add_argument("--family", choices=["exchange", "index", "etf", "flow", "settle"], default="exchange", help="R41: `settle` — the funding settlement as a scheduled per-name event (the rate due, into it and after it), R37's frame → <run>_settle/; R37: `flow` — the forced-flow signature at 1h and 4h (open interest left, a far move, the takers with it → a reversal), R26's frame → <run>_flow/; R26: `index` — the US index family (beta, beta × the index's move) with R22's shift null → output/audit/<run>_index/; R27: `etf` — the ETF flows, F2 only → <run>_etf/")
    au.add_argument("--twelve", action="store_true", help="--family index: the twelve on the same grid as a second universe (one family of ten) → output/audit/twelve_index/")
    au.add_argument("--jobs", type=int, default=4)
    po = sub.add_parser("pool", help="R42: the saved decisions of several backtest runs of one strategy re-priced on one market under today's unit, pooled, with the flip null on the union → output/backtest/<name>/pool.md (see ft2/pool.py)")
    po.add_argument("runs", nargs="+", help="run directory names under output/backtest/")
    po.add_argument("--exec", default="taker", choices=["taker", "maker", "maker_ev", "maker_trade"])
    po.add_argument("--draws", type=int, default=2000, help="flip-null draws (default 2000)")
    po.add_argument("--seed", type=int, default=0)
    po.add_argument("--name", default="pool", help="output directory under output/backtest/")
    po.add_argument("--split", help="YYYY-MM-DD: each run's trades summarised before / from this date (R42's gate (iv))")
    po.add_argument("--taker-bps", type=float, default=5.0)
    po.add_argument("--maker-bps", type=float, default=2.0)
    ag = sub.add_parser("allgbm", help="P8 (R87): one LightGBM model on every per-name input in hand, the members' next day against their peers, held out by name "
                                       "group and by time → output/allgbm/r87/read.md (see ft2/allgbm.py)")
    ag.add_argument("action", choices=["run", "cover", "confirm", "confirm5", "confirmpre", "refit"])
    ag.add_argument("--name", help="output directory under output/allgbm/ (default r87)")
    ag.add_argument("--folds", nargs="*", default=None, help="cover: F3 F4 (default) or F5 — features only, no forecast, no IC")
    ag.add_argument("--coins", action="store_true", help="cover --folds F5: the coins-only member list (ft2/screen_members_f5_coins.csv)")
    fd = sub.add_parser("f5data", help="decision CO1: the Data line for F5's members (ft2/screen_members_f5.csv) — 5m klines, funding, metrics, the hourly trade "
                                       "mix; every old row checked; no label, no forecast → output/f5data/ (see ft2/f5data.py)")
    fd.add_argument("action", choices=["klines", "funding", "metrics", "mix"])
    f6p = sub.add_parser("f6", help="R91's session on F6 (PLAN §8 R91 … R106; scripts/r91_chain.sh): lists, the Data line (klines, funding, metrics, mix, costmerge OLD NEW OUT), cover, build (validity (0)–(2), the ONE build, "
                                    "the three frozen files' forecasts), r91 / r98 / r99 (the reads behind their own guards), order (the ledger's F6 rows, the next read); selfcheck = the selection code on F5's "
                                    "blocks against the frozen F5 list, label-free. Everything but selfcheck, wholecheck, srcplan and order refuses before F6's last bar (see ft2/f6.py). "
                                    "spot / coinbase / korea / hl / wiki = the hourly sources extended in time for the names their frozen lists keep (ft2/f6src.py; a failed step leaves the "
                                    "source as it was); srcplan = what those steps will find on this disk, any day, no value read. rows91 / rows93 / rows98 / rows99 / rows99fetch / rows99e = the DESCRIBED "
                                    "rows of each block from the saved fills, legs and forecasts, after its ledger row (ft2/f6rows.py; they decide nothing)")
    f6p.add_argument("action", choices=["lists", "selfcheck", "klines", "funding", "metrics", "mix", "costmerge", "cover", "build", "r91", "r98", "r99", "order", "wholecheck",
                                        "srcplan", "spot", "coinbase", "korea", "hl", "wiki", "rows91", "rows93", "rows98", "rows99", "rows99fetch", "rows99e", "rowsdu1", "n60"])
    f6p.add_argument("rest", nargs="*", help="costmerge: OLD NEW OUT; n60: the step (lists, klines, funding, metrics, mix, costmerge OLD NEW OUT, spot, coinbase, korea, hl, wiki, cover, build, book, selfcheck) — "
                                             "R108 (II), F6's next sixty (ft2/f6next.py)")
    pld = sub.add_parser("pooled", help="R108 (PLAN §8): R99's unchanged one-day book pooled over F6 + F7 — read: validity, P60 (the sixty) and P120 (the 120 names) against t ≥ 2.05, the ledger's one row; "
                                        "once, in F7's session on or after 2027-10-01 10:00 UTC, after F7's own reads. order: what the ledger and the disk hold of its conditions, any day (see ft2/pooled.py)")
    pld.add_argument("action", choices=["read", "order"])
    qfl = sub.add_parser("queuefill", help="decision DH3-no (PLAN P8): the queue-aware fill rule from the quote recorder's files, a SKETCH — run: a saved book's legs by R93's four print rules and by the "
                                           "queue rule, the comparison, the 30-second diagnostics; no gate, no word, no ledger row. Refuses before the F6 session and before (R106, F6) (see ft2/queuefill.py)")
    qfl.add_argument("action", choices=["run"])
    qfl.add_argument("--book", default="r99", help="the saved book under output/allbook/ (default: R99's)")
    pdt = sub.add_parser("predata", help="decision CU1: the Data line for the members before F1 (ft2/screen_members_pre.csv) — 5m klines of 2021-09/10, the spot, Coinbase and "
                                         "Bithumb hours of 2021-11 → 2023-03 for the frozen lists' names; every old row checked; no label → output/predata/ (see ft2/predata.py)")
    pdt.add_argument("action", choices=["klines", "klinescheck", "spot", "coinbase", "korea"])
    nd = sub.add_parser("next60data", help="decision CW1: the Data line for the next sixty (ft2/screen_next60_*.csv; F5's PERPETUAL rows) — the 5m klines, funding and metrics files "
                                           "each list row needs, the tables written a name at a time, every old row checked; `cover --seg` the features-only cover; no label → "
                                           "output/next60data/ (see ft2/next60data.py)")
    nd.add_argument("action", choices=["plan", "klines", "klinescheck", "funding", "metrics", "metricscheck", "mix", "cover"])
    nd.add_argument("--seg", choices=["pre", "f12", "f34", "f5"], help="cover: the segment")
    t6 = sub.add_parser("third60data", help="decision DB1: the Data line for the third sixty (the screener's ranks 121–180; ft2/screen_third60_*.csv, F5's PERPETUAL rows) — "
                                            "next60data's functions on the third lists (before-copies tagged db1), `cover --seg`, and `costcount`: the name-days with a cost row "
                                            "by turnover tier beside the members' and the next sixty's; no label → output/third60data/ (see ft2/third60data.py)")
    t6.add_argument("action", choices=["plan", "klines", "klinescheck", "funding", "metrics", "metricscheck", "mix", "cover", "costcount"])
    t6.add_argument("--seg", choices=["pre", "f34", "f5"], help="cover: the segment")
    tb = sub.add_parser("thirdbook", help="P8 (R102): the frozen trees (A) and R99's frozen one-day short book (B) read ONCE on the third sixty (the screener's ranks 121–180; "
                                          "F3+F4, F5's coins) — read: one silent pass, every validity before any IC or money number, the gate on the third sixty alone, the "
                                          "ledger rows; describe: the described rows from the saved files → output/thirdbook/r102/ (see ft2/thirdbook.py)")
    tb.add_argument("action", choices=["read", "describe"])
    sup = sub.add_parser("supply", help="P8 (decision DF1): size and float, label-free — year: CoinPaprika's free 365 days of market cap for every frozen list's coins, fetched once (resumable) → output/supply/year.parquet; "
                                        "live: the serve host's daily recorded files → output/supply/live.parquet (see ft2/supply.py, scripts/supply_live.py)")
    sup.add_argument("action", choices=["year", "live"])
    rfx = sub.add_parser("refit", help="R105 (PLAN §8): the refit's recipe by the declared development ladder on the spent cells — build: the eight builds with the ten new inputs, cached, a LABEL-FREE report "
                                       "(output/refit/r105/build.md); dev: validity, B0 and the six steps, the keep rule, the recipe and the ONE final fit, the ledger rows — once (see ft2/refitdev.py)")
    rfx.add_argument("action", choices=["build", "dev", "forward"], help="forward = R106: R105's frozen file on F6 as described rows, no gate — the LAST read of R91's session (ft2/refitfwd.py)")
    for k, h in (("fc105", "R105's file's forecast on F6 (default output/refit/r106/forecast.parquet, written by refitfwd.forecast_file)"), ("fc89", "R89's file's (R91's read)"), ("fc98", "R98's file's")):
        rfx.add_argument(f"--{k}", default=None, help="forward: " + h)
    rfx.add_argument("--only", default=None, help="build: one tag (pre, f12, f34, f5, n_pre, n_f12, n_f34, n_f5)")
    rfd = sub.add_parser("refitdata", help="R105's Data line, label-free — plan: the 5m months of the year before each list name's first block against the disk (no network); fetch: the missing months into their OWN root "
                                           "(data/raw/external/binance_refit/ — the slice is not touched); table: data/refit_daily_max.parquet + data/refit_first_bar.csv (see ft2/refitdata.py)")
    rfd.add_argument("action", choices=["plan", "fetch", "table"])
    sec = sub.add_parser("sector", help="P8 (decision DE2): the sector map, label-free — fetch: CoinGecko's categories of every frozen list's coins (resumable; the work VM) → data/raw/external/coingecko_coin/; "
                                        "build: the rule applied → output/sector/ (see ft2/sector.py)")
    sec.add_argument("action", choices=["fetch", "build"])
    tfi = sub.add_parser("tradfi", help="P8 (decision DK1): the stock / ETF / commodity perpetuals around their cash market's closed hours, the label-free audit — cal: the closure calendar; "
                                        "fetch / ingest: the 5m index bars before F6 (the work VM); audit: counts and spreads of the closure move to two hours before the reopening (see ft2/tradfi.py)")
    tfi.add_argument("action", choices=["cal", "fetch", "ingest", "audit", "wkaudit", "read", "confirm", "kread", "nread", "ncheck", "wfetch", "wcheck", "wread", "xread", "echeck", "eread", "limread", "wncheck", "wnread", "wcread", "wkcheck", "wkread"])
    wkp = sub.add_parser("wkpaper", help="P8 (decision EI1, 2026-12-24): R109's weekend book on PAPER and the order book's depth, recorded forward on the serve host — no order, no key. "
                                         "run: the weekend's session (the timer's call); status: one line; report: the measured cost by order size and the paper positions (described); "
                                         "replay: a passed weekend's feature and sides from the live kline call, label-free (see ft2/wkpaper.py, docs/SERVE.md)")
    wkp.add_argument("action", choices=["run", "status", "report", "replay"])
    wkp.add_argument("--saturday", default=None, help="replay: the weekend's Saturday, YYYY-MM-DD")
    dpt = sub.add_parser("daypart", help="P8 (R111, decision DM1): a coin's return by part of the day on the screener's F1+F2 members — read: the registered read, ONCE, on the work VM (see ft2/daypart.py)")
    dpt.add_argument("action", choices=["read"])
    dbd = sub.add_parser("deepbid", help="P8 (decision DW, 2026-12-11): an order resting AWAY from the touch on the screener's F1+F2 members — audit: the LABEL-FREE count of strict trade-throughs "
                                         "per distance (a bar's low / high against a price fixed from the bar before; nothing after a fill is read; see ft2/deepbid.py)")
    dbd.add_argument("action", choices=["audit", "read", "confirm"])   # confirm: R119 (registered 2026-12-11 19:20 UTC) — the BUY held an hour on F3+F4's members, ONCE
    qtf = sub.add_parser("quotefill", help="R117 (registered 2026-12-11; decision DW2): the archive quote test — R115's saved positions of 2023-05-16 → 2024-03-30 resting their two orders "
                         "under the queue rule on every change of the best bid / ask (the archive's bookTicker), paired against crossing. precheck = the files and the positions by the registration, "
                         "no file of a position read; fetch = the two archives per leg name-day, reduced (resumable; --limit 1 is the probe); read = validity, the ledger row, D and its sentence — ONCE")
    qtf.add_argument("action", choices=["precheck", "fetch", "read"])
    qtf.add_argument("--workers", type=int, default=4)
    qtf.add_argument("--limit", type=int, default=None, help="fetch: the first n name-days only")
    sqz = sub.add_parser("squeeze", help="P8 (decision DC1): the one-day squeeze on the training span F1+F2 — count: the LABEL-FREE count of the name-days (ranks 1–120) with an "
                                         "outcome bar, a whole path and each input known at 00:00; timestamps only → output/squeeze/ (see ft2/squeeze.py)")
    sqz.add_argument("action", choices=["count", "read", "forward"])
    cx = sub.add_parser("cxcost", help="decision CX1: the wide names' cost MEASURED (the archive's ±0.2 % depth band and tape) against costwide's pooled proxy — "
                                       "sample | fetch | validity | measure → output/cxcost/ (see ft2/cxcost.py)")
    cx.add_argument("action", choices=["sample", "fetch", "validity", "measure"])
    da = sub.add_parser("dacost", help="decision DA2: the wide names' measured taker leg in the 00:00–00:10 UTC window against the same name-day's median book, "
                                       "per tier — measure → output/dacost/ (see ft2/dacost.py)")
    da.add_argument("action", choices=["measure"])
    hb = sub.add_parser("histbook", help="R101: R99's frozen one-day short book read once on the members' history (PRE, F3+F4, F5's coins), taker, the pooled gate — "
                                         "score (F3+F4's forecast of the frozen file, validity 2) → read (validity, the three books, the gate, the ledger) → describe (see ft2/histbook.py)")
    hb.add_argument("action", choices=["score", "read", "describe"])
    tsp = sub.add_parser("trainspan", help="R115: R99's frozen one-day short book read once on the training span (F1+F2's members) through the pre-history-only fit of the frozen recipe "
                                           "(R105's W1 of B0, fitted again and checked identical), taker, pooled with R101's three printed rows — read (validity, the ledger row, the book, "
                                           "the three words) → describe; FT2_COMMIT=<the commit's id> (see ft2/trainspan.py)")
    tsp.add_argument("action", choices=["read", "describe"])
    hgb = sub.add_parser("hedgebuy", help="DH4: the hedge a book can buy — per day of the book's four historical samples the statistic's basket against BTC, BTC + ETH, the twelve "
                                           "and the day's sixty (drift, tracking sd, funding, a round trip's cost); market series only, one run (see ft2/hedgebuy.py)")
    hgb.add_argument("action", choices=["run", "du1"], help="run: DH4 (one run); du1: the split of the basket's outside names and the ONE re-pricing of the saved positions' hedge leg (decision DU, one run)")
    hm = sub.add_parser("histmaker", help="R107: R101's saved positions resting instead of crossing, the paired difference per position under R93's four fill rules, read once — "
                                          "precheck (md5, the arithmetic; no trade file) → fetch (the legs' fates per sample → data/r107_tape/) → read (validity on all three, the sentence, the ledger, "
                                          "the described rows → output/histmaker/r107/; see ft2/histmaker.py)")
    hm.add_argument("action", choices=["precheck", "fetch", "read", "describe"])
    hm.add_argument("--sample", choices=["pre", "f34", "f5"], default=None, help="fetch: one sample (default: the three)")
    hm.add_argument("--workers", type=int, default=6)
    cy = sub.add_parser("cycost", help="decision CY1: the wide names' cost rows refitted on CX1's measurements, checked on held-out names, rebuilt, and the money rows "
                                       "of R90 / R97 (B) / R100 (B) re-priced on their saved fills — cells | check | rebuild | reexec → output/cycost/ (see ft2/cycost.py)")
    cy.add_argument("action", choices=["cells", "check", "rebuild", "reexec"])
    n6 = sub.add_parser("next60", help="P8 (R100): the frozen trees' file on the next sixty (the screener's ranks 61–120) — a: validity, the forecast, the pooled IC and its gate; "
                                       "b: the twelve declared forms of a slow short book and the choice → output/next60/r100/ (see ft2/next60.py)")
    n6.add_argument("action", choices=["a", "b"])
    ab = sub.add_parser("allbook", help="P8 (R90): R89's saved forecast as an hourly long-top-tenth / short-bottom-tenth book of F5's coins, priced with the names' own costs → output/allbook/r90/read.md (see ft2/allbook.py)")
    ab.add_argument("action", choices=["run", "tapefetch", "tape", "daybook"], help="run: R90; tapefetch / tape: R92 — the maker at the trade level on R90's positions (the VM's fetch-and-simulate, then the read); with --name r93: R93 — the maker execution of R91's positions on F6 (once, after R91's read); with --name r98 / r99: that registration's maker sentence on its own taker book; daybook: R99 (D) — the one-day short book on F6 (once, after R91's and R93's rows)")
    ab.add_argument("--name", help="output directory under output/allbook/ (default r90)")
    hz = sub.add_parser("horizon", help="P8 (R22): the longer hold — what a signal's top tenth earns against its bottom tenth over 3 and 7 days, on the cells of a "
                                        "`transferbook` run → output/horizon/<run>/horizon.md (see ft2/horizon.py)")
    hz.add_argument("run", nargs="?", help="the run's directory name under output/backtest/")
    hz.add_argument("--holds", nargs="*", type=int, default=None, help="in 5m bars (default 864 2016; with --pre 2016)")
    hz.add_argument("--pre", action="store_true", help="R23: the open-interest score on the months before F1 (ft2/screen_members_pre.csv) → output/horizon/pre/horizon.md")
    hz.add_argument("--mom", action="store_true", help="R43: the 188 screener members' 4- and 12-week trailing return at 14- and 28-day holds, R22's frame → output/horizon/mom_screen/horizon.md")
    hz.add_argument("--vol", action="store_true", help="R86: the 188 members' trailing 4-week volatility and largest one-day move at 14- and 28-day holds, R43's frame, the registered sign negative → output/horizon/vol_screen/horizon.md")
    hz.add_argument("--rev1w", action="store_true", help="R57: the week's move (mom_1w) at a one-week hold on F3+F4's 216 members, one shot, the registered sign negative, gap 15 days → output/horizon/rev1w_f34/ (with --folds F1 F2 the reference on the 188, rev1w_f12)")
    hz.add_argument("--folds", nargs="*", default=None, help="--rev1w: the folds (default F3 F4)")
    hz.add_argument("--registration", default=None, help="--rev1w: R<n> — required for confirmation folds (logged once the number exists)")
    hz.add_argument("--book", action="store_true", help="R35: the month-mean of the ±1 % imbalance and the raw imbalance at 3 and 7 days on the names whose book is in hand → output/horizon/book_<universe>/horizon.md")
    hz.add_argument("--universe", choices=["both", "new", "screen"], default=None, help="--book only: `both` — the twelve and universe.NEW (default, R35); `new` — the 32 alone; `screen` — the 188 screener members (R36)")
    hz.add_argument("--name", help="output directory under output/horizon/ (default: the run's name; with --pre, pre)")
    hz.add_argument("--reexecute", metavar="TAG", help="--pre: R23's read made again after a defect in the measurement (PLAN §3), logged as R23/TAG")
    ix = sub.add_parser("index", help="P8 (B3, PLAN §9 #7): the US index CFDs from Dukascopy's public datafeed → data/raw/external/dukascopy/, data/index_1m.parquet, output/index_inventory.md (see ft2/index.py)")
    ix.add_argument("action", choices=["fetch", "ingest", "inventory"])
    ix.add_argument("--source", choices=["histdata", "dukascopy"], default="histdata", help="fetch/ingest: HistData (the parquet; default) or Dukascopy (the cross-check; throttled)")
    ix.add_argument("--start", default=None, help="fetch: first day (default FP's first day, 2020-05-01; histdata: its year)")
    ix.add_argument("--end", default=None, help="fetch --source dukascopy: last day inclusive (default yesterday UTC)")
    ix.add_argument("--symbols", nargs="*", default=None, help="US500 US100 (default both)")
    dvp = sub.add_parser("dvol", help="P8 (R54, PLAN §9 #7): Deribit's implied volatility index, daily, from the public endpoint → data/raw/external/deribit/, data/dvol.parquet, output/dvol_inventory.md (see ft2/dvol.py)")
    dvp.add_argument("action", choices=["fetch", "ingest", "inventory"])
    dvp.add_argument("--currencies", nargs="*", default=None, help="default BTC ETH SOL")
    dvp.add_argument("--start", default="2021-01-01", help="fetch: the first day asked for")
    cbp = sub.add_parser("coinbase", help="P8 (decision AT2): the Coinbase spot premium per name as a source — products, hourly candles from the public API → data/raw/external/coinbase/, data/coinbase_1h.parquet, output/coinbase_audit.md (see ft2/coinbase.py)")
    cbp.add_argument("action", choices=["products", "fetch", "ingest", "audit"])
    cbp.add_argument("--start", default="2023-04-01", help="fetch: the first hour asked for")
    cbp.add_argument("--end", default=None, help="fetch: the last hour (default now)")
    cbp.add_argument("--products", nargs="*", default=None, help="a subset of the products (default all of the universe's)")
    cbp.add_argument("--universe", choices=["twelve", "members"], default="twelve",
                     help="twelve (default): the twelve's products → data/coinbase_1h.parquet; members (AX1 (i)): the screener's members' <BASE>-USD products → data/coinbase_1h_members.parquet, output/coinbase_members_audit.md")
    cbp.add_argument("--listed-only", action="store_true", help="fetch: skip the products the saved listing does not list (run `products` first)")
    krp = sub.add_parser("krw", help="P8 (decision BB1 (i)): the Korean premium per name as a source — Upbit's / Bithumb's KRW markets for the twelve and the screener's members, hourly candles from the public API → data/raw/external/<venue>/, data/krw_1h_<venue>.parquet, output/krw_<venue>_audit.md (see ft2/krw.py)")
    krp.add_argument("action", choices=["markets", "fetch", "ingest", "audit"])
    krp.add_argument("--venue", choices=["upbit", "bithumb"], required=True)
    krp.add_argument("--start", default="2023-04-01", help="fetch: the first hour asked for")
    krp.add_argument("--end", default=None, help="fetch: the last hour (default now)")
    krp.add_argument("--markets", nargs="*", default=None, help="a subset of the markets (default all KRW-<BASE> of the twelve and the members, plus KRW-USDT)")
    krp.add_argument("--listed-only", action="store_true", help="fetch: skip the markets the saved listing does not hold (run `markets` first)")
    klp = sub.add_parser("krlist", help="P8 (decision BM1): the Korean LISTING of an existing perpetual as a per-name event — the source audit from the KRW parquets' first bars: events (the candidates and the lists to freeze → output/krlist/), bars (the event names' 5m bars over t0 − 2 d → t0 + 8 d counted; --fetch fetches the missing months and re-ingests the archive slice under a fingerprint), audit (counts, ages, hours, the arriving crowd's volume share → output/krlist/audit.md). Nothing priced (see ft2/krlist.py)")
    klp.add_argument("action", choices=["events", "bars", "audit"])
    klp.add_argument("--fetch", action="store_true", help="bars: fetch the missing monthly 5m klines of the event names and re-ingest candles_5m_archive (fingerprint before and after)")
    ffp = sub.add_parser("fundfreq", help="P8 (decision BU1): the funding-settlement-frequency CHANGE of a running perpetual as a per-name RULE event — the source audit from funding_archive's interval_h: events (every change with its flags and the lists to freeze → output/fundfreq/), notices (catalog 49's 'Settlement Frequency' / 'Funding Rate' titles on disk and their detail pages; --fetch fetches the details from the VM), bars (the event names' 5m bars over t0 − 2 d → t0 + 8 d counted), audit (counts, the trailing funding, the trigger row, the notice lag, the run-up row, the cost rows → output/fundfreq/audit.md). Nothing after t0 read (see ft2/fundfreq.py)")
    ffp.add_argument("action", choices=["events", "notices", "bars", "audit"])
    ffp.add_argument("--fetch", action="store_true", help="notices: fetch the missing detail pages (the VM reaches www.binance.com; the laptop does not); bars: fetch the F3+F4 events' missing monthly 5m klines and re-ingest candles_5m_archive under a fingerprint (F5's months are decision BV's)")
    ugp = sub.add_parser("upgrades", help="P8 (decision CD1): the scheduled NETWORK UPGRADE / HARD FORK of a name, dated by the exchange to the minute, as a per-name EVENT — the source audit from Binance's CMS catalog 157 'Maintenance Updates': list (the catalog on disk; --fetch re-fetches it from the VM), details (the upgrade titles' bodies and the stated time parsed; --fetch fetches the missing bodies), events (every notice with its flags and the lists to freeze → output/upgrades/), bars (the event names' 5m bars over min(release, t0 − 2 d) → t0 + 8 d counted; --fetch fetches the F1+F2 events' missing months and re-ingests candles_5m_archive under a fingerprint), audit (counts, the lead, the stated-time rule, the hours, the ages, the bars, the 0o (i) cells, the cost rows → output/upgrades/audit.md). Nothing priced (see ft2/upgrades.py)")
    ugp.add_argument("action", choices=["list", "details", "events", "bars", "audit"])
    ugp.add_argument("--fetch", action="store_true", help="list / details: fetch from www.binance.com (the VM reaches it; the laptop does not); bars: fetch the F1+F2 events' missing monthly 5m klines and re-ingest candles_5m_archive under a fingerprint")
    ugp.add_argument("--tags", nargs="*", default=["f12"], help="bars --fetch: the frozen lists whose events' missing months are fetched (f12 — decision CD1's audit; f34 — decision CE1's Data line)")
    dlp = sub.add_parser("delist", help="P8, R122: a perpetual one hour from its settlement against the index it is settled at — check: the validity lines, label-free; read: ONCE (see ft2/delist.py)")
    dlp.add_argument("action", choices=["check", "read"])
    rlp = sub.add_parser("roll", help="P8, R125: the last free hour before a roll step of the oil and gas perpetuals' index — a position on the side of the last funding stamp, from five minutes after it to five minutes before the maintenance hour — check: the validity lines and the noise, label-free; read: ONCE (see ft2/roll.py)")
    rlp.add_argument("action", choices=["check", "read"])
    okp = sub.add_parser("okxwk", help="P8, R126: R109's weekend book (A) on OKX's own bars of the same 29 stock perpetuals, priced by walking OKX's recorded 400-level order book — an exploration of a second venue — probe: one mid-week book file's layout; fetch; check: label-free; read: ONCE (see ft2/okxwk.py)")
    okp.add_argument("action", choices=["probe", "fetch", "check", "read"])
    okf = sub.add_parser("okxf6", help="P8, R127: R126's rule and pricing on OKX's own bars of the same 29 stock perpetuals on the 14 weekends R124 read on this exchange (2026-09-19 … 12-19) — an exploration, no ledger row; fetch and check are label-free, read runs ONCE")
    okf.add_argument("action", choices=["fetch", "check", "read"])
    hlp = sub.add_parser("hlwk", help="P8, R133: R109's weekend rule on Hyperliquid xyz's SEALED hourly bars (27 names + the two index stand-ins), gross only, two words — an exploration on a third venue's prices, no ledger row; check: label-free (seals, the cut, counts, clocks, dollars); read: ONCE (see ft2/hlwk.py)")
    hlp.add_argument("action", choices=["check", "read"])
    pmp = sub.add_parser("pm", help="P8, R134: a prediction market's hourly \"Bitcoin Up or Down\" bets — at 30 and 15 minutes before the hour ends, the first taker BUY of each side against a four-number rule fitted on the hours to 2026-01-31; the word on 2026-02-01 … 09-14, two words, no ledger row; check: label-free (counts and clocks); read: ONCE (see ft2/pm.py)")
    pmp.add_argument("action", choices=["check", "read"])
    ntp = sub.add_parser("notices", help="P8 (decision DN1): the exchange's WARNING NOTICES on a name whose perpetual already trades — the Monitoring Tag extended to its token, the token's spot delisting, the perpetual's own delisting — as a per-name EVENT: the label-free source audit. events (the candidates from binance_events.parquet, the lists to freeze), bars (the windows' bar counts; --fetch the missing months from the VM), audit (the counts a registration needs; no price read)")
    ntp.add_argument("action", choices=["events", "bars", "funding", "audit"])
    ntp.add_argument("--fetch", action="store_true", help="bars: fetch the missing monthly 5m klines of the lists in --tags and re-ingest candles_5m_archive under a fingerprint; funding (decision DO): fetch the monthly fundingRate files of the rows' windows for the lists in --tags and add the settlements funding_archive does not hold (every old row kept to the digit, nothing stamped at or after F5's end) — without --fetch the settlements per row are counted only")
    ntp.add_argument("--tags", nargs="*", default=["f14"], help="bars --fetch: the frozen lists whose rows' missing months are fetched (f14 — the exploration list; f5 only on a licensed confirmation)")
    nep = sub.add_parser("noticeevent", help="P8, R113 (decision DN1): the exchange's WARNING NOTICE on a name — the Monitoring Tag extended to its token or the token's spot delisting — the perpetual SOLD at the first 5m bar closing after the notice, 1 and 3 days against the members of the block that holds t, the gate on the 10 % trimmed mean over the family of two holds on the frozen ft2/notices_f14.csv's tag and spot_delist rows (72 cells; the perpetual's own delisting described) — `fingerprint` saves the archive slice's per-name fingerprint before the run, `run` reads R113 ONCE → output/listing/r113/ (FT2_COMMIT=<the commit's id>; a second run is refused), `check` compares the fingerprint after (see ft2/noticeevent.py)")
    nep.add_argument("action", choices=["fingerprint", "run", "check", "confirm"])   # confirm: R114 (PLAN §8), F5's frozen rows, ONCE → output/listing/r114/ (with `fingerprint --name r114` before and `check --name r114` after)
    nep.add_argument("--name", default=None, help="the run's folder under output/listing/ (default r113)")
    nep.add_argument("--tag", default=None, choices=["funding", "live"], help="`live` (§8 'R113 — the re-execution `live`', decision DP1): the seven rows on contracts dead at their notice named out, 65 cells, into output/listing/r113_live/, once. `funding`: a RE-EXECUTION the plan names (PLAN §3; §8 'R113 — the re-execution `funding`', decision DO-f): the read made again as registered into output/listing/r113_<tag>/ with validity (8) — the settlements in every cell's hold; the first read's folder is not touched; once per tag")
    gvp = sub.add_parser("govlist", help="P8 (decision CG1): a protocol's own GOVERNANCE VOTE (Snapshot) as a per-name EVENT — the source audit: spaces (the hub's ranking paged and saved; the symbol join to our bases, one space a base, the hand check's exclusions; --fetch from the VM), proposals (every proposal of the kept spaces; --fetch), events (every closed vote with its flags — t0 = the END, ts_known = created, the winner, the kind, the 7-day collapse as cell_all / cell_big flags — and the lists to freeze → output/govlist/), bars (the names' 5m bars over min(created, end − 2 d) → end + 8 d counted; --fetch fetches the F1+F2 events' missing months under a fingerprint), audit (counts, the kinds, the winners, the hours, the lead, the 0o (i) cells, rule (a)'s B_i from the names' own cost rows, the unreached DAOs → output/govlist/audit.md). Nothing priced (see ft2/govlist.py)")
    gvp.add_argument("action", choices=["spaces", "proposals", "events", "bars", "audit"])
    gvp.add_argument("--fetch", action="store_true", help="spaces / proposals: fetch from hub.snapshot.org (the VM); bars: fetch the F1+F2 events' missing monthly 5m klines and re-ingest candles_5m_archive under a fingerprint")
    gvp.add_argument("--tags", nargs="*", default=["f12"], help="bars --fetch: the frozen lists whose events' missing months are fetched")
    gvp.add_argument("--flag", default=None, help="bars --fetch: only the rows carrying this flag (cell_big) are fetched for (decision CI2's Data line: the big cut's months, not the whole-vote rows')")
    cxp = sub.add_parser("cexflow", help="P8 (decision CK1): the exchange's OWN on-chain balance per token (DefiLlama's CEX adapter for Binance, free, keyless) as a per-name EVENT — the source audit: fetch (the whole file saved raw + the wallet list's commit days; the known-at probe's halves), ingest (→ data/cex_balance.parquet for our bases), events (every |change| ≥ 5 % between consecutive stamps with its flags, side, member_at_t0 and the lists to freeze → output/cexflow/), bars (the names' 5m bars over t0 − 2 d → t0 + 8 d counted; --fetch fetches the missing months under a fingerprint), knownat (the two newest raw files compared on every amount), audit (counts, the names, the sizes, the stamp's hour, the 0o (i) cells, rule (a)'s B_i, the revert share described → output/cexflow/audit.md). Nothing priced (see ft2/cexflow.py)")
    cxp.add_argument("action", choices=["fetch", "ingest", "events", "bars", "knownat", "audit"])
    cxp.add_argument("--fetch", action="store_true", help="bars: fetch the frozen events' missing monthly 5m klines and re-ingest candles_5m_archive under a fingerprint")
    cxp.add_argument("--tags", nargs="*", default=["f12"], help="bars --fetch: the frozen lists whose events' missing months are fetched")
    cxp.add_argument("--flag", default=None, help="bars --fetch: only the rows carrying this flag (member_at_t0) are fetched for — the registered population's months, not the non-members'")
    spp = sub.add_parser("spot", help="P8 (decision BH1): Binance's own spot market per member as a source — the archive's spot monthly 1h klines for the twelve's and the screener's members' <BASE>USDT markets (the taker-buy columns) → data/raw/external/binance_spot/, data/spot_1h.parquet, output/spot_audit.md (see ft2/spot.py)")
    spp.add_argument("action", choices=["symbols", "fetch", "ingest", "audit"])
    spp.add_argument("--start", default="2023-04-01", help="fetch: the first month asked for")
    spp.add_argument("--end", default=None, help="fetch: the last month (default F5's end)")
    spp.add_argument("--symbols", nargs="*", default=None, help="a subset (perpetual or spot symbols; default every base of the twelve and the members)")
    spp.add_argument("--listed-only", action="store_true", help="fetch: only the spot symbols the saved listing holds (run `symbols` first)")
    wkp = sub.add_parser("wiki", help="P8 (decision BP1): attention per name from outside every exchange — Wikipedia's daily pageviews of the token's article for the twelve's and the screener's members' bases: the names (the Korean venues' lists, CoinGecko), the candidate articles resolved and a proposed pick checked by hand into ft2/wiki_articles.csv, the known-at probe, the fetch → data/raw/external/wikipedia/, data/wiki_views.parquet, output/wiki_audit.md (see ft2/wiki.py)")
    wkp.add_argument("action", choices=["names", "articles", "probe", "fetch", "ingest", "audit"])
    wkp.add_argument("--start", default="2021-12-01", help="fetch / ingest: the first day")
    wkp.add_argument("--end", default=None, help="fetch / ingest: the last day (default yesterday / today)")
    mxp = sub.add_parser("mix", help="P8 (R73, decision BR1): the perpetual's hourly participant mix per member — the trade count, quote volume and taker-buy quote volume summed from the archive's 5m kline zips already on the work VM → data/perp_mix_1h.parquet, output/perp_mix_audit.md (see ft2/mix.py)")
    mxp.add_argument("action", choices=["ingest", "audit", "fingerprint"])
    mxp.add_argument("--symbols", nargs="*", default=None, help="ingest: a subset of the member symbols (default every member with 5m zips)")
    hlp = sub.add_parser("hl", help="P8 (decision BJ2): Hyperliquid's hourly funding and mark premium per name as a source — the venue's info API for the twelve's and the screener's members' coins, Binance's 1h premium index beside them → data/raw/external/hyperliquid/, data/hl_funding_1h.parquet, data/premium_1h.parquet, output/hl_audit.md (see ft2/hl.py)")
    hlp.add_argument("action", choices=["symbols", "fetch", "bnprem", "ingest", "audit"])
    hlp.add_argument("--start", default="2023-04-01", help="fetch / bnprem: the first stamp / month asked for")
    hlp.add_argument("--end", default=None, help="fetch / bnprem: the last stamp / month (default F5's end)")
    hlp.add_argument("--symbols", nargs="*", default=None, help="a subset (perpetual symbols or the venue's coins; default every coin of the twelve and the members)")
    mvp = sub.add_parser("magvol", help="P8 (R54): magnitude against implied — the candle-built realised-vol forecast against DVOL in forecasting BTC's and ETH's realised volatility at 1 and 7 days → output/magvol/<name>/magvol.md (see ft2/magvol.py)")
    mvp.add_argument("--holds", nargs="*", type=int, default=[1, 7], help="horizons in days (default 1 7)")
    mvp.add_argument("--names", nargs="*", default=None, help="the family's names (default BTCUSDT ETHUSDT)")
    mvp.add_argument("--name", default="f12", help="output directory under output/magvol/")
    stp = sub.add_parser("straddle", help="R55: the one-day at-the-money straddle's history on BTC and ETH from Deribit's public chart endpoint and its touch on Tardis's free days → data/raw/external/deribit/straddle/, data/straddle_*.parquet, output/straddle_inventory.md (see ft2/straddle.py)")
    stp.add_argument("action", choices=["fetch", "quotes", "ingest", "inventory"])
    stp.add_argument("--currencies", nargs="*", default=None, help="default BTC ETH")
    stp.add_argument("--start", default=None, help="fetch: first day (default F1's)")
    stp.add_argument("--end", default=None, help="fetch: end, exclusive (default F2's)")
    vbp = sub.add_parser("varbook", help="R55: the one-day variance position signed by R54's forecast against the straddle's own implied, hedged, at Deribit's prices and the project's hedge costs → output/varbook/<name>/ (see ft2/varbook.py)")
    vbp.add_argument("--name", default="f12")
    vmp = sub.add_parser("varmonth", help="decision AQ2 (a described row): the variance premium at a MONTHLY tenor on BTC and ETH — the at-the-money straddle sold after the previous monthly expiry, hedged daily and hourly, settled at expiry, Deribit's expired-option bars → data/raw/external/deribit/varmonth/, output/varmonth/<name>/ (see ft2/varmonth.py)")
    vmp.add_argument("action", choices=["fetch", "run"])
    vmp.add_argument("--currencies", nargs="*", default=None, help="default BTC ETH")
    vmp.add_argument("--end", default=None, help="fetch: the last expiry to ask for (default yesterday)")
    vmp.add_argument("--name", default="all", help="run: output directory under output/varmonth/")
    mqp = sub.add_parser("magvolq", help="R56: R54's forecast against the ONE-DAY implied — does the candle-and-index forecast add to the straddle's own break-even volatility in forecasting BTC's and ETH's realised volatility over the next day? → output/magvolq/<name>/ (see ft2/magvolq.py)")
    mqp.add_argument("--name", default="f12", help="output directory under output/magvolq/")
    osp = sub.add_parser("optsrc", help="P8 (decision AL1, after R54): the option-price source audit — what Deribit's public API, Tardis's free days and Binance's option archive serve for a one-day straddle's price, spread and fees → data/raw/external/{deribit/audit,tardis,binance_options}/, output/optsrc_audit.md (see ft2/optsrc.py)")
    osp.add_argument("action", choices=["audit"])
    osp.add_argument("--sources", nargs="*", default=None, help="deribit tardis binance (default all)")
    et = sub.add_parser("etf", help="P8 (B3′, PLAN §9 #7): the US spot-ETF net flows from Farside's tables → data/raw/external/farside/, data/etf_flows.parquet, output/etf_inventory.md (see ft2/etf.py)")
    et.add_argument("action", choices=["fetch", "ingest", "inventory"])
    et.add_argument("--no-wayback", action="store_true", help="inventory: skip the known-at measurement on the Wayback Machine's snapshots of the live page")
    et.add_argument("--hours", nargs="*", type=int, default=None, help="inventory: fetch only the snapshots taken at these UTC hours (default all)")
    et.add_argument("--cached", action="store_true", help="inventory: the known-at measurement on the snapshots already under data/raw/external/farside/wayback/, no fetch")
    et.add_argument("--per-hour", type=int, default=3, help="inventory: at most this many snapshots per UTC hour, spread over the archive (0 = all; the Wayback Machine throttles)")
    ix.add_argument("--workers", type=int, default=None, help="fetch --source dukascopy: concurrent requests (default 3; the feed throttles)")
    ev = sub.add_parser("events", help="P8 (PLAN §9 #8): token unlock schedules (DefiLlama, with the Wayback Machine's snapshots as the known-at) and Binance's listing / delisting announcements → data/unlock_events.parquet, data/unlock_asof.parquet, data/binance_events.parquet, output/events_inventory.md (see ft2/events.py)")
    ev.add_argument("action", choices=["fetch", "ingest", "inventory"])
    ev.add_argument("--source", nargs="*", choices=["llama", "binance", "wayback"], default=None, help="fetch: which sources (default all three; binance answers from the work VM, not from every network)")
    ev.add_argument("--reverse", action="store_true", help="fetch --source wayback: the months from the newest (a second machine working towards the first; the archive throttles per address)")
    ev.add_argument("--cached", action="store_true", help="inventory: no network — the archive's first-month listing is read from its cached copy")
    ls = sub.add_parser("listing", help="P8, R28: the new listing — `select` freezes the launches of F1+F2 from Binance's announcements and the archive's first files → output/listing/launches_f12.csv; `run` reads what a new contract earns against the screener's members over 1, 3, 7, 30 days → output/listing/r28/ (see ft2/listing.py)")
    ls.add_argument("action", choices=["select", "run", "confirm"])
    ls.add_argument("--folds", nargs="*", default=None, help="select: F1 F2 (default) or F3 F4 → output/listing/launches_f12.csv / launches_f34.csv")
    ls.add_argument("--name", default=None, help="run / confirm: the output directory under output/listing/ (default r28 / r29)")
    ls.add_argument("--registration", default=None, help="confirm: R29 — a guarded read of F3+F4, made once and logged")
    ke = sub.add_parser("krevent", help="P8, R70 (decision BN2) and R71 (BO1): the Korean listing of an existing perpetual sold from the close of its first KRW hour — `fingerprint` saves the archive slice's per-name fingerprint before a run, `run` reads R70 on the frozen ft2/krlistings_f12.csv → output/listing/r70/, `check` compares the fingerprint after; `recheck` reproduces R70's pricing through the confirmation's path, `confirm --registration R71` the confirmation on the frozen ft2/krlistings_f34.csv, 1 day, once → output/listing/r71/ (see ft2/krevent.py)")
    ke.add_argument("action", choices=["fingerprint", "run", "check", "recheck", "confirm"])
    ke.add_argument("--name", default=None, help="run / confirm: the output directory under output/listing/ (default r70 / r71); fingerprint / check: the tag of the fingerprint files (r71 for the confirmation)")
    ke.add_argument("--reexecute", default=None, help="confirm: the tag of a re-execution the plan names (PLAN §3; `re-execution `<tag>``) — logged as R<n>/<tag> beside the first read, which stays")
    ke.add_argument("--registration", default=None, help="confirm: R71 — a guarded read of F3+F4, made once and logged before the market is loaded; `recheck` reproduces R70's pricing through the confirmation's path first (validity (3))")
    ue = sub.add_parser("upgevent", help="P8, R80 (decision CD1): the scheduled network upgrade of a name SOLD at the first 5m bar closing after the exchange's stated hour, 1/3/7 days against the F1+F2 members, the gate on the 10 % trimmed mean — `fingerprint` saves the archive slice's per-name fingerprint before the run, `run` reads R80 on the frozen ft2/upgrades_f12.csv → output/listing/r80/, `check` compares the fingerprint after (see ft2/upgevent.py)")
    ue.add_argument("action", choices=["fingerprint", "run", "check"])
    ue.add_argument("--reexecute", metavar="TAG", default=None, help="run: a registered read made again after a defect in the measurement (PLAN §3) — only of folds the registration has read, only under a tag the plan names, once per tag; logged as R<n>/<tag>")
    ue.add_argument("--name", default=None, help="the run's folder under output/listing/ (default r80 — R80 on the frozen F1+F2 list; `r81` — decision CE1's confirmation read on the frozen F3+F4 list, R80's path with upgevent.Spec swapped: one gate hold (1 day), the guard rows (R81, F3) / (R81, F4) in the ledger before the market, the money row through the harness hedged with the members)")
    ge = sub.add_parser("govevent", help="P8, R83 (decision CH1): the END of a name's governance vote on Snapshot — the name SOLD at the first 5m bar closing after the vote closes, 1 day against the F1+F2 members (3 days described), the gate on the 10 % trimmed mean of the 1-day hold alone on the frozen ft2/govvotes_f12.csv's cell_big rows; the cell_all rows described — `fingerprint` saves the archive slice's per-name fingerprint before the run, `run` reads R83 → output/listing/r83/, `check` compares the fingerprint after (see ft2/govevent.py)")
    ge.add_argument("action", choices=["fingerprint", "run", "check"])
    ge.add_argument("--name", default=None, help="the run's folder under output/listing/ (default r83)")
    ce = sub.add_parser("cexevent", help="P8, R85 (decision CL1): the exchange's OWN on-chain balance jump — a member SOLD at the first 5m bar closing after the day's point is known (t0 + the lag, 8 h; 6 h by the 06:00 UTC probe), 1 day against the F1+F2 members (3 days described), the gate on the 10 %% trimmed mean of the 1-day hold alone on the frozen ft2/cexflow_f12.csv's members' inflow cells; the outflow mirror and the non-members' cells described; gate (a) = output/cexflow/knownat.json IDENTICAL from the 2026-11-13 fetch — `fingerprint` saves the archive slice's per-name fingerprint before the run, `run` reads R85 → output/listing/r85/, `check` compares the fingerprint after; --name r94: R94 (decision CM1) — the confirmation on the frozen ft2/cexflow_f34.csv's members' cells, both sides sold, 3 days, the guard rows (R94, F3) / (R94, F4), once (see ft2/cexevent.py)")
    ce.add_argument("action", choices=["fingerprint", "run", "check", "control"])
    ce.add_argument("--name", default=None, help="the run's folder under output/listing/ (default r85)")
    fdp = sub.add_parser("fundep", help="P8 (decision BY1): the EXTREME trailing-day funding of a running perpetual WITHOUT the exchange's flag as a per-name event population — the source audit from funding_archive: events (the 24-hour rolling sum of the settled rate per name; an episode = the first settlement at |sum| ≥ 2 % a day after 14 quiet days, the name ≥ 30 d old; every episode with its flags and the lists per fold pair to freeze → output/fundep/), audit (the frozen lists' counts, the eligibility rule on the F1+F2 list in R75's frame with every dropped cell named, the F3+F4 / F5 bars a Data line would fetch → output/fundep/audit.md). Nothing after t0 read, nothing priced (see ft2/fundep.py)")
    fdp.add_argument("action", choices=["events", "audit"])
    fdp.add_argument("--threshold", type=float, default=0.02, help="events: |the 24-hour sum of the settled rate| at t0 as a fraction (default 0.02 = 2 %% a day; 0.01 and 0.03 are counted beside as described rows)")
    fe = sub.add_parser("fundevent", help="P8, R75 (decision BV1): the exchange's squeeze flag bought — LONG the perpetual at the at-floor shortenings of its funding interval on the frozen ft2/fundfreq_f34.csv, 1/3/7 days against the F3+F4 members — `fingerprint` saves the archive slice's per-name fingerprint before the run, `run --registration R75` the guarded read of F3+F4 (the ledger rows before the market) → output/listing/r75/, `check` compares the fingerprint after; `run --registration R77` (decision BY1) the same frame on the frozen ft2/fundep_f12.csv — the extreme-funding episode bought, F1+F2, no guard, the gate on the 10 %% trimmed mean → output/listing/r77/ (`fingerprint --name r77`, `check --name r77`); `data` is decision BW1's Data line (the 2026 months of the F5 names, F4's last block and BTC fetched and ingested under the fingerprint, the funding rows appended, the coverage → output/listing/r76_data/) and `data --registration R78` decision BZ1's (the F3+F4 episode names' missing monthly 5m files from the frozen ft2/fundep_f34.csv, the slice re-ingested under the fingerprint, the funding archive checked and left → output/listing/r78_data/; `costwide --symbols` for the names runs after it in scripts/r78_data.sh); `confirm --registration R76` the confirmation read of F5 in money (R75's candidate bought a week, hedged with F4's last block) → output/listing/r76/, `confirm --registration R78` the SOLD side at the crossing held ONE day on the frozen F3+F4 episode list in money, the members bought as the hedge, the gate on the 10 %% trimmed mean with the heavy and the unflagged clauses, the guard rows (R78, F3) / (R78, F4) first → output/listing/r78/ (`fingerprint --name r78`, `check --name r78`); `confirm --registration R79` (decision CB1) the SOLD side AFTER THE EXCHANGE'S HOUR on the frozen F1+F2 episode list — the unit sold at t0 + 70 min only when no shortening is stamped by the decision bar's close (t0 + 65 min), one day, the members bought as the hedge, the trimmed gate with the heavy clause, NO guard row (the exploration folds), the entries at + 10 min / + 4 h / + 8 h / + 24 h and the first hour described → output/listing/r79/ (`fingerprint --name r79`, `check --name r79`; see ft2/fundevent.py)")
    fe.add_argument("action", choices=["fingerprint", "run", "check", "data", "datacheck", "confirm"])
    fe.add_argument("--name", default=None, help="run / confirm: the output directory under output/listing/ (default: the registration's — r75, r77, r76, r78); fingerprint / check: the tag of the fingerprint files")
    fe.add_argument("--registration", default=None, help="run: R75 — F3+F4 are read once, logged before the funding archive and the market are loaded; R77 — F1+F2 on the episode list, no ledger row; confirm: R76 — F5 read once, the row (R76, F5) first; R78 — F3+F4 on the episode list, the rows (R78, F3) / (R78, F4) first; data: R78 — decision BZ1's Data line (default: BW1's)")
    fe.add_argument("--reexecute", default=None, help="run: the tag of a re-execution the plan names (PLAN §3) — logged as R<n>/<tag> beside the first read, which stays")
    sv =sub.add_parser("serve", help="P7: R14 paper-traded live on the serve host → output/serve/ (see ft2/serve.py, docs/SERVE.md)")
    sv.add_argument("action", choices=["seed", "fetch", "start", "decide", "mark", "status", "check", "replay", "ledger"])
    sv.add_argument("--src", default="data/candles_5m.parquet", help="seed: the collector's 5m candles (on the work VM)")
    sv.add_argument("--dst", default=None, help="seed: where to write (default data/serve/candles_seed.parquet)")
    sv.add_argument("--folds", nargs="*", default=["F3", "F4"], help="replay: the folds to replay hour by hour")
    sv.add_argument("--against", default="output/backtest/r16_ridgebook_1d_ho12_f34", help="replay: the harness run to reproduce")
    args = p.parse_args(argv)
    return {"smoke": cmd_smoke, "ingest": cmd_ingest, "inventory": cmd_inventory, "archive": cmd_archive, "tape": cmd_tape,
            "cost": cmd_cost, "costpre": cmd_costpre, "ceiling": cmd_ceiling, "backtest": cmd_backtest, "universe": cmd_universe,
            "delist": cmd_delist, "roll": cmd_roll, "okxwk": cmd_okxwk, "okxf6": cmd_okxf6, "hlwk": cmd_hlwk, "pm": cmd_pm, "allgbm": cmd_allgbm, "f5data": cmd_f5data, "f6": cmd_f6, "pooled": cmd_pooled, "queuefill": cmd_queuefill, "predata": cmd_predata, "next60data": cmd_next60data, "third60data": cmd_third60data, "thirdbook": cmd_thirdbook, "squeeze": cmd_squeeze, "trainspan": cmd_trainspan, "hedgebuy": cmd_hedgebuy, "sector": cmd_sector, "tradfi": cmd_tradfi, "wkpaper": cmd_wkpaper, "daypart": cmd_daypart, "quotefill": cmd_quotefill, "deepbid": cmd_deepbid, "supply": cmd_supply, "refitdata": cmd_refitdata, "refit": cmd_refit, "next60": cmd_next60, "cxcost": cmd_cxcost, "cycost": cmd_cycost, "dacost": cmd_dacost, "histbook": cmd_histbook, "histmaker": cmd_histmaker, "allbook": cmd_allbook, "costwide": cmd_costwide, "makercost": cmd_makercost, "serve": cmd_serve, "index": cmd_index, "etf": cmd_etf, "dvol": cmd_dvol, "coinbase": cmd_coinbase, "krw": cmd_krw, "krlist": cmd_krlist, "fundfreq": cmd_fundfreq, "upgrades": cmd_upgrades, "notices": cmd_notices, "noticeevent": cmd_noticeevent, "govlist": cmd_govlist, "cexflow": cmd_cexflow, "fundep": cmd_fundep, "spot": cmd_spot, "wiki": cmd_wiki, "mix": cmd_mix, "hl": cmd_hl, "optsrc": cmd_optsrc, "straddle": cmd_straddle, "varbook": cmd_varbook, "varmonth": cmd_varmonth, "magvolq": cmd_magvolq, "magvol": cmd_magvol, "events": cmd_events, "listing": cmd_listing, "krevent": cmd_krevent, "upgevent": cmd_upgevent, "govevent": cmd_govevent, "cexevent": cmd_cexevent, "fundevent": cmd_fundevent, "screen": cmd_screen, "membersbook": cmd_membersbook, "audit": cmd_audit, "horizon": cmd_horizon, "pool": cmd_pool}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
