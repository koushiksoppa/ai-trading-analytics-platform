# Testing

```bash
pytest                       # full suite, offline (about 8 minutes; dashboard AppTests dominate)
pytest -k "not dashboard"    # faster loop without Streamlit page renders
pytest tests/test_signals.py # one area
pip check                    # dependency consistency
```

The suite needs no network and no API key. The LLM is a scripted fake, option chains in tests
are synthetic fixtures built inside the tests, and the database is a temporary SQLite file.

| File | Covers |
|---|---|
| `test_core.py` | v2 indicators, risk, engine (look-ahead guard), optimisers, pairs, factors |
| `test_quant_research.py`, `test_moving_averages.py` | statistics; SMA/EMA lab, crossovers, timeframes |
| `test_execution.py` | signal-close vs next-open fills, deferred fills, costs once, no look-ahead |
| `test_signals.py` | indicators, conditions, state machine (stops, targets, reversals), all rule strategies (no look-ahead), runner, BANKNIFTY data |
| `test_options*.py` | pricing, Greeks, IV, contracts, payoffs (exact vs brute force), 33 templates, multi-expiry, intraday session/settlement, templates, data validation, backtester, payoff-chart serialisation |
| `test_strategy_library.py` | completeness, specificity, status honesty, STRATEGIES.md drift |
| `test_research_v4.py` | comparison and disclosures, validation (test period untouched), sensitivities, regimes, Monte Carlo labelling, portfolio analytics |
| `test_montecarlo.py`, `test_monte_carlo_dashboard.py` | both bootstrap methods (contiguous blocks, permutations, serial dependence kept vs removed), seed reproducibility, percentile bands and KPIs, exact probability of loss and drawdown on known paths, invalid parameters, empty/short data, service on real snapshot data, the lab page (AppTest) |
| `test_api.py`, `test_api_v4.py` | REST endpoints, validation errors, agent tools |
| `test_ai_layer.py` | tool allowlist, approvals, grounding, RAG, orchestrator |
| `test_dashboard*.py`, `test_options_dashboard.py` | every page renders (Streamlit AppTest), strategy selection, labels, BANKNIFTY handling, templates |

Regenerate the strategy reference after editing the catalog:

```bash
python -m qtap strategy-docs
```
