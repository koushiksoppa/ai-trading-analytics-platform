"""Command line interface: ``python -m qtap <command>``."""

import argparse
import time

from qtap import pipelines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qtap", description="Quant Trading & Market Analytics Platform")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="technical + risk snapshot for one ticker")
    p.add_argument("ticker", nargs="?", default="RELIANCE.NS")
    p.add_argument("--live", action="store_true", help="download fresh data instead of the snapshot")

    sub.add_parser("download", help="refresh the NSE data snapshot from Yahoo Finance")
    sub.add_parser("factors", help="cross-sectional factor research")
    sub.add_parser("pairs", help="cointegration pairs trading")
    sub.add_parser("portfolio", help="portfolio construction / risk allocation")
    sub.add_parser("ml", help="walk-forward ML stock selection")
    p = sub.add_parser("walkforward", help="walk-forward optimisation of timing strategies")
    p.add_argument("ticker", nargs="?", default="^NSEI")
    sub.add_parser("all", help="run every research pipeline")

    args = parser.parse_args(argv)
    t0 = time.time()

    if args.command == "analyze":
        pipelines.run_analyze(args.ticker, live=args.live)
    elif args.command == "download":
        from qtap.data.loader import download_universe
        close = download_universe()
        print(f"Downloaded {close.shape[1]} tickers, {len(close)} days")
    elif args.command == "walkforward":
        print(pipelines.run_walkforward(args.ticker))
    elif args.command == "all":
        for name in ("factors", "pairs", "portfolio", "ml", "walkforward"):
            print(f"\n>>> {name}")
            print(getattr(pipelines, f"run_{name}")())
    else:
        print(getattr(pipelines, f"run_{args.command}")())

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
