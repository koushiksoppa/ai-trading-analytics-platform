"""Options research templates.

Templates are *starting configurations* for research, not recommendations and
not claims that a setup is profitable. Every field can be changed (entry/exit
time, expiry choice, strikes, premium and IV filters, stop, target, lots,
costs). Templates marked ``requires_intraday`` can only be backtested on
timestamped intraday option-chain data; the daily snapshot and the simulated
chain cannot run them.
"""

from dataclasses import dataclass, field, fields

from qtap.options.backtest import OptionsBacktestConfig
from qtap.options.costs import CostModel


@dataclass(frozen=True)
class ResearchTemplate:
    key: str
    name: str
    group: str
    description: str
    config: dict
    requires_intraday: bool = False
    notes: tuple = field(default_factory=tuple)


TEMPLATES = {t.key: t for t in [
    # ---------------------------------------------------------------- 0DTE (intraday data required)
    ResearchTemplate("zero_dte_iron_condor", "0DTE intraday iron condor", "0DTE",
                     "Sell an iron condor on the morning of expiry and close it before the 15:30 settlement. "
                     "Tests whether same-day time decay outweighs intraday moves.",
                     {"strategy": "iron_condor", "offset": 4, "width": 2, "expiry_day_only": True,
                      "min_days_to_expiry": 0, "entry_time": "09:30", "exit_time": "15:15",
                      "stop_loss_pct": 100.0, "profit_target_pct": 50.0},
                     requires_intraday=True,
                     notes=("Gamma risk is extreme on expiry day; small index moves change the P&L quickly.",)),
    ResearchTemplate("zero_dte_iron_butterfly", "0DTE intraday iron butterfly", "0DTE",
                     "Sell the ATM straddle and buy wings on expiry morning; close before settlement.",
                     {"strategy": "iron_butterfly", "width": 4, "expiry_day_only": True, "min_days_to_expiry": 0,
                      "entry_time": "09:30", "exit_time": "15:15", "stop_loss_pct": 50.0, "profit_target_pct": 25.0},
                     requires_intraday=True),
    ResearchTemplate("zero_dte_credit_spread", "0DTE defined-risk credit spread", "0DTE",
                     "Sell an out-of-the-money put credit spread on expiry morning (switch to a bear call spread "
                     "for a bearish view).",
                     {"strategy": "bull_put_spread", "offset": 3, "width": 2, "expiry_day_only": True,
                      "min_days_to_expiry": 0, "entry_time": "09:30", "exit_time": "15:15",
                      "stop_loss_pct": 100.0, "profit_target_pct": 60.0},
                     requires_intraday=True),
    # ---------------------------------------------------------------- 9:20 AM (intraday data required)
    ResearchTemplate("nine_twenty_short_straddle", "9:20 AM short straddle", "9:20 AM",
                     "Sell the ATM straddle at 09:20 on the nearest expiry with a per-position stop, exit by 15:15.",
                     {"strategy": "short_straddle", "entry_time": "09:20", "exit_time": "15:15",
                      "min_days_to_expiry": 0, "stop_loss_pct": 25.0},
                     requires_intraday=True,
                     notes=("Unlimited-loss structure; the stop is checked on bar closes, so gaps can exceed it.",)),
    ResearchTemplate("nine_twenty_short_strangle", "9:20 AM short strangle", "9:20 AM",
                     "Sell an OTM strangle at 09:20 with a stop, exit by 15:15.",
                     {"strategy": "short_strangle", "offset": 4, "entry_time": "09:20", "exit_time": "15:15",
                      "min_days_to_expiry": 0, "stop_loss_pct": 30.0},
                     requires_intraday=True),
    # ---------------------------------------------------------------- 45 DTE (daily data is enough)
    ResearchTemplate("dte45_short_strangle", "45 DTE short strangle", "45 DTE",
                     "Sell an OTM strangle in the monthly expiry closest to 45 days; take profit at 50% of the "
                     "credit or exit at 21 days to expiry.",
                     {"strategy": "short_strangle", "offset": 6, "expiry_kind": "target_dte", "target_dte": 45,
                      "min_days_to_expiry": 30, "profit_target_pct": 50.0, "exit_days_before_expiry": 21,
                      "stop_loss_pct": 200.0}),
    ResearchTemplate("dte45_short_straddle", "45 DTE short straddle", "45 DTE",
                     "Sell the ATM straddle about 45 days out; manage at 25% profit or 21 days to expiry.",
                     {"strategy": "short_straddle", "expiry_kind": "target_dte", "target_dte": 45,
                      "min_days_to_expiry": 30, "profit_target_pct": 25.0, "exit_days_before_expiry": 21,
                      "stop_loss_pct": 100.0}),
    ResearchTemplate("dte45_calendar", "45 DTE call calendar", "45 DTE",
                     "Sell a near-month ATM call and buy the next-month ATM call; closes at the front expiry.",
                     {"strategy": "call_calendar", "expiry_kind": "target_dte", "target_dte": 30,
                      "min_days_to_expiry": 20, "back_min_gap_days": 20}),
    # ---------------------------------------------------------------- expiry day
    ResearchTemplate("expiry_day_credit_spread", "Expiry-day defined-risk credit spread", "Expiry day",
                     "On daily data: enter a put credit spread the day before expiry and let it settle. With "
                     "intraday data, add entry/exit times to manage it on expiry day itself.",
                     {"strategy": "bull_put_spread", "offset": 3, "width": 2, "min_days_to_expiry": 1,
                      "exit_days_before_expiry": 0, "stop_loss_pct": 100.0}),
    # ---------------------------------------------------------------- volatility regimes
    ResearchTemplate("high_iv_iron_condor", "High-IV: iron condor (defined risk)", "Volatility regime",
                     "Sell premium only when ATM implied volatility ranks in the top third of the past year, "
                     "with defined-risk wings and a stop.",
                     {"strategy": "iron_condor", "offset": 4, "width": 4, "iv_rank_min": 67.0, "iv_lookback": 252,
                      "stop_loss_pct": 100.0, "profit_target_pct": 50.0}),
    ResearchTemplate("low_iv_long_straddle", "Low-IV: long straddle research", "Volatility regime",
                     "Buy the ATM straddle only when ATM implied volatility ranks in the bottom third of the past "
                     "year, betting on a volatility expansion.",
                     {"strategy": "long_straddle", "iv_rank_max": 33.0, "iv_lookback": 252}),
    ResearchTemplate("low_iv_long_strangle", "Low-IV: long strangle research", "Volatility regime",
                     "Cheaper variant: buy an OTM strangle when implied volatility ranks low.",
                     {"strategy": "long_strangle", "offset": 4, "iv_rank_max": 33.0, "iv_lookback": 252}),
    # ---------------------------------------------------------------- calendar / volatility
    ResearchTemplate("double_calendar_research", "Double calendar (volatility)", "Calendar & volatility",
                     "Short front-month OTM strangle against long back-month strangle at the same strikes.",
                     {"strategy": "double_calendar", "offset": 4, "back_min_gap_days": 6}),
]}


def build_config(key: str, overrides: dict | None = None, costs: CostModel | None = None) -> OptionsBacktestConfig:
    """Config for a template with user overrides; unknown keys are rejected."""
    if key not in TEMPLATES:
        raise ValueError(f"unknown template {key!r}; choose from {sorted(TEMPLATES)}")
    allowed = {f.name for f in fields(OptionsBacktestConfig)} - {"costs"}
    cfg = {**TEMPLATES[key].config, **(overrides or {})}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"unknown template settings {sorted(unknown)}")
    return OptionsBacktestConfig(**cfg, costs=costs or CostModel())


def catalog() -> list[dict]:
    return [{"key": t.key, "name": t.name, "group": t.group, "description": t.description, "config": t.config,
             "requires_intraday": t.requires_intraday, "notes": list(t.notes),
             "status": "Requires additional data (intraday option chains)" if t.requires_intraday
             else "Backtestable on daily chains (historical CSV or simulated)"} for t in TEMPLATES.values()]
