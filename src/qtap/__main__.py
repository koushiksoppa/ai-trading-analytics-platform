"""Command line interface: ``python -m qtap <command>``."""

import argparse
import time

from qtap import pipelines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qtap", description="AI Trading Analytics Platform")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="technical + risk snapshot for one ticker")
    p.add_argument("ticker", nargs="?", default="RELIANCE.NS")
    p.add_argument("--live", action="store_true", help="download fresh data instead of the snapshot")

    sub.add_parser("download", help="refresh the NSE data snapshot from Yahoo Finance")
    sub.add_parser("strategy-docs", help="regenerate docs/STRATEGIES.md from the strategy library")
    p = sub.add_parser("add-index", help="download, validate and add one index (e.g. ^NSEBANK) to the snapshot")
    p.add_argument("symbol")
    sub.add_parser("factors", help="cross-sectional factor research")
    sub.add_parser("pairs", help="cointegration pairs trading")
    sub.add_parser("portfolio", help="portfolio construction / risk allocation")
    sub.add_parser("ml", help="walk-forward ML stock selection")
    p = sub.add_parser("walkforward", help="walk-forward optimisation of timing strategies")
    p.add_argument("ticker", nargs="?", default="^NSEI")
    sub.add_parser("all", help="run every research pipeline")
    p = sub.add_parser("research", help="agentic research workflow -> markdown report (no LLM needed)")
    p.add_argument("ticker", nargs="?", default="RELIANCE.NS")
    p.add_argument("--out", help="also write the report to this file")
    p.add_argument("--no-narrative", action="store_true", help="skip the LLM summary even if a key is set")
    p = sub.add_parser("ask", help="ask the AI research assistant (needs OPENAI_API_KEY or GROQ_API_KEY)")
    p.add_argument("question")

    args = parser.parse_args(argv)
    t0 = time.time()

    if args.command == "analyze":
        pipelines.run_analyze(args.ticker, live=args.live)
    elif args.command == "download":
        from qtap.data.loader import download_universe
        close = download_universe()
        print(f"Downloaded {close.shape[1]} tickers, {len(close)} days")
    elif args.command == "strategy-docs":
        from qtap.config import PROJECT_ROOT
        from qtap.strategy_library import to_markdown
        out = PROJECT_ROOT / "docs" / "STRATEGIES.md"
        out.write_text(to_markdown() + "\n", encoding="utf-8")
        print(f"wrote {out}")
    elif args.command == "add-index":
        import json
        from qtap.data.loader import add_index_to_snapshot
        print(json.dumps(add_index_to_snapshot(args.symbol), indent=2))
    elif args.command == "walkforward":
        print(pipelines.run_walkforward(args.ticker))
    elif args.command == "research":
        from pathlib import Path
        from qtap.ai.orchestrator import run_research_workflow
        result = run_research_workflow(args.ticker, narrative=not args.no_narrative)
        if result["status"] != "completed":
            raise SystemExit(result["error"])
        print(result["report_markdown"])
        if args.out:
            Path(args.out).write_text(result["report_markdown"], encoding="utf-8")
            print(f"Report written to {args.out}")
    elif args.command == "ask":
        from qtap.ai.llm import LLMError
        from qtap.ai.orchestrator import ask
        try:
            result = ask(args.question)
        except LLMError as exc:
            raise SystemExit(str(exc))
        print(result["answer"])
        g = result["grounding"]
        print(f"\n[tools: {', '.join(result['tools_used']) or 'none'}; "
              + ("all figures matched tool outputs]" if g["grounded"]
                 else f"UNVERIFIED figures: {', '.join(g['ungrounded_numbers'])}]"))
        for a in result["approvals"]:
            print(f"[approval pending: {a['id']} {a['tool_name']}]")
    elif args.command == "all":
        for name in ("factors", "pairs", "portfolio", "ml", "walkforward"):
            print(f"\n>>> {name}")
            print(getattr(pipelines, f"run_{name}")())
    else:
        print(getattr(pipelines, f"run_{args.command}")())

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
