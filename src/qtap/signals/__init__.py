"""Rule-based signal engine for the Equity & Technical Strategy Lab.

indicators  -> pure functions of bars known at each close
conditions  -> crossover events (previous vs current bar) and state comparisons
engine      -> position state machine (entries, exits, stops, targets, long/short)
strategies  -> registered strategy families with parameter schemas
runner      -> backtest through the standard engine with a chosen execution model
"""
