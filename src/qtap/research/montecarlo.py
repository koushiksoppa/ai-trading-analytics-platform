"""Monte Carlo simulation lab: resample historical strategy returns into many equity paths.

Two real-world resampling methods (both inherit every bias of the history they use):

* ``block_bootstrap``: the stationary block bootstrap from
  :func:`qtap.research.validation.block_bootstrap_paths`. Blocks of consecutive
  returns are kept together, so short-run dependence (volatility clustering,
  trending runs) survives inside each block.
* ``shuffle``: a random permutation of the individual historical returns. Every
  return is used once per pass, in random order. This destroys all time-series
  dependence, so the two methods are *not* equivalent. When the horizon equals
  the history length every shuffled path has the same terminal wealth (a product
  does not depend on order); only the path, and therefore the drawdown, changes.

The simulation is separate from the UI: the dashboard and the service layer call
:func:`simulate`, which returns plain NumPy arrays and dicts.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qtap.research.validation import block_bootstrap_paths, path_statistics

METHODS = {
    "block_bootstrap": "Block bootstrap",
    "shuffle": "Random shuffle bootstrap",
}
METHOD_NOTES = {
    "block_bootstrap": ("Stationary block bootstrap: paths are stitched from blocks of consecutive historical "
                        "returns with a random (geometric) length averaging the block size. Short-run dependence "
                        "such as volatility clustering is kept inside each block."),
    "shuffle": ("Random shuffle: the individual historical returns are randomly reordered (sampled without "
                "replacement; longer horizons concatenate independent shuffles). This removes all time-series "
                "dependence, so volatility clusters and losing streaks are broken up and drawdowns usually look "
                "milder than under the block bootstrap. It is not equivalent to the block bootstrap."),
}
PERCENTILES = (5, 25, 50, 75, 95)
MIN_RETURNS = 30
MAX_PATHS = 10_000
MAX_CELLS = 10_000_000  # n_paths * horizon, about 80 MB per float64 array
MAX_SHUFFLE_WORK = 200_000_000  # n_paths * passes * history length: elements shuffled, about 6 s
SHUFFLE_CHUNK_CELLS = 1_000_000  # values shuffled together: ~8 MB buffer, or one history row if longer
DISCLAIMER = ("Simulations are hypothetical scenarios based on historical return behavior, not predictions or "
              "guaranteed future outcomes.")


def shuffle_paths(returns, n_paths=1000, horizon=None, seed=0) -> np.ndarray:
    """Random-permutation bootstrap: an (n_paths, horizon) array of reordered historical returns.

    Each row is a random permutation of the history (truncated to ``horizon``). A horizon
    longer than the history concatenates independent permutations, so every return is
    used equally often before any is reused.

    Memory: rows are shuffled in chunks of ``max(1, SHUFFLE_CHUNK_CELLS // history length)``
    rows, so scratch space no longer scales with ``n_paths``. The chunk buffer is about
    ``SHUFFLE_CHUNK_CELLS`` values (8 MB) for histories up to that length and one full
    history row for longer ones; ``rng.permuted`` adds a temporary copy of the chunk, so
    the measured peak is roughly two to three buffers. The output still scales with
    ``n_paths * horizon``. Chunks
    are processed pass by pass and in row order, which consumes the generator exactly as a
    single ``rng.permuted`` over all rows did: results are identical for a given seed.
    Runtime still grows with ``n_paths * passes * history length``, because exact
    permutations shuffle the whole history even when the horizon is short.
    """
    r = pd.Series(returns).dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 2:
        raise ValueError("need at least 2 returns to shuffle")
    horizon = horizon or n
    rng = np.random.default_rng(seed)
    out = np.empty((n_paths, horizon))
    rows = max(1, SHUFFLE_CHUNK_CELLS // n)
    for col in range(0, horizon, n):  # one pass per history length
        width = min(n, horizon - col)
        for i in range(0, n_paths, rows):
            block = np.tile(r, (min(rows, n_paths - i), 1))
            rng.permuted(block, axis=1, out=block)
            out[i:i + len(block), col:col + width] = block[:, :width]
    return out


@dataclass
class MonteCarloResult:
    method: str
    n_paths: int
    horizon: int
    block: int | None
    seed: int
    periods: int
    initial_capital: float
    history_length: int
    percentiles: dict          # {5: array(horizon + 1), ...} equity in currency, step 0 = start
    sample_paths: np.ndarray   # (k, horizon + 1) representative equity paths in currency
    sample_ranks: list         # terminal-wealth rank percentile of each sample path
    terminal: np.ndarray       # wealth multiple per path
    cagr: np.ndarray
    max_drawdown: np.ndarray   # negative fractions
    notes: list = field(default_factory=list)

    @property
    def kpis(self) -> dict:
        c = self.initial_capital
        return {
            "paths": self.n_paths,
            "prob_loss": float(np.mean(self.terminal < 1)),
            "median_terminal": float(np.median(self.terminal) * c),
            "p5_terminal": float(np.percentile(self.terminal, 5) * c),
            "p95_terminal": float(np.percentile(self.terminal, 95) * c),
            "median_cagr": float(np.median(self.cagr)),
            "median_max_drawdown": float(np.median(self.max_drawdown)),
            # drawdowns are negative, so the 95th percentile *tail* is the 5th percentile value
            "tail_max_drawdown": float(np.percentile(self.max_drawdown, 5)),
        }

    def distribution_percentiles(self) -> pd.DataFrame:
        """Percentiles of terminal wealth, total return, CAGR and max drawdown across paths."""
        cols = {"Terminal wealth": self.terminal * self.initial_capital, "Total return": self.terminal - 1,
                "CAGR": self.cagr, "Max drawdown": self.max_drawdown}
        return pd.DataFrame({k: {f"p{p}": float(np.percentile(v, p)) for p in PERCENTILES} for k, v in cols.items()})

    def path_table(self) -> pd.DataFrame:
        """One row per simulated path (for CSV export)."""
        return pd.DataFrame({
            "path": np.arange(1, self.n_paths + 1),
            "terminal_wealth": self.terminal * self.initial_capital,
            "total_return": self.terminal - 1,
            "cagr": self.cagr,
            "max_drawdown": self.max_drawdown,
        })


def validate(n_returns: int, method: str, n_paths: int, horizon: int, block: int | None, seed: int) -> None:
    """Raise ValueError with a readable message for any invalid configuration."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")
    for name, v in (("number of paths", n_paths), ("horizon", horizon), ("seed", seed)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if not 1 <= n_paths <= MAX_PATHS:
        raise ValueError(f"number of paths must be between 1 and {MAX_PATHS:,}")
    if horizon < 1:
        raise ValueError("horizon must be at least 1 bar")
    if seed < 0:
        raise ValueError("seed must be zero or positive")
    if n_paths * horizon > MAX_CELLS:
        raise ValueError(f"paths x horizon is {n_paths * horizon:,} cells; reduce either so it is at most "
                         f"{MAX_CELLS:,}")
    if n_returns < MIN_RETURNS:
        raise ValueError(f"only {n_returns} historical returns; at least {MIN_RETURNS} are needed - "
                         "choose a longer historical period")
    if method == "shuffle" and n_paths * -(-horizon // n_returns) * n_returns > MAX_SHUFFLE_WORK:
        raise ValueError(f"shuffling {n_returns:,} returns for {n_paths:,} paths is too much work (each path "
                         f"shuffles the whole history); use at most "
                         f"{MAX_SHUFFLE_WORK // (-(-horizon // n_returns) * n_returns):,} paths or a shorter period")
    if method == "block_bootstrap":
        if isinstance(block, bool) or not isinstance(block, (int, np.integer)) or block < 1:
            raise ValueError("block size must be a positive integer")
        if n_returns < 2 * block:
            raise ValueError(f"block size {block} needs at least {2 * block} historical returns "
                             f"(have {n_returns}); use a smaller block or a longer period")


def _representative(equity: np.ndarray, terminal: np.ndarray, k: int) -> tuple[np.ndarray, list]:
    """Paths at evenly spaced terminal-wealth ranks (shows the spread without plotting every path)."""
    k = min(k, len(terminal))
    order = np.argsort(terminal, kind="stable")
    pos = np.unique(np.linspace(0, len(order) - 1, k).round().astype(int))
    return equity[order[pos]], [float(100 * p / max(len(order) - 1, 1)) for p in pos]


def simulate(returns, method="block_bootstrap", n_paths=1000, horizon=252, block=20, seed=0, periods=252,
             initial_capital=1_000_000.0, n_samples=40) -> MonteCarloResult:
    """Run one Monte Carlo configuration on historical periodic returns.

    Wealth convention matches :func:`qtap.research.validation.monte_carlo_returns`:
    terminal = product(1 + r), CAGR = terminal ** (periods / horizon) - 1,
    probability of loss = P(terminal < 1). Drawdown = equity / running peak - 1, with the
    starting capital counted as the first peak (a loss on bar 1 is a drawdown).
    """
    r = pd.Series(returns, dtype=float).dropna()
    if not np.isfinite(r.to_numpy()).all():
        raise ValueError("returns contain non-finite values")
    if (r < -1).any():
        raise ValueError("returns below -100% are not valid periodic returns")
    validate(len(r), method, n_paths, horizon, block, seed)
    if not initial_capital > 0:
        raise ValueError("initial capital must be positive")
    if method == "block_bootstrap":
        paths = block_bootstrap_paths(r, n_paths, horizon, block, seed)
    else:
        paths = shuffle_paths(r, n_paths, horizon, seed)
    stats = path_statistics(paths, periods, include_start=True)
    equity = np.hstack([np.ones((n_paths, 1)), np.cumprod(1 + paths, axis=1)]) * initial_capital
    del paths
    bands = np.percentile(equity, PERCENTILES, axis=0)
    samples, ranks = _representative(equity, stats["terminal"], n_samples)
    notes = [METHOD_NOTES[method]]
    if method == "shuffle" and horizon == len(r):
        notes.append("Horizon equals the history length, so every shuffled path ends at the same wealth; only "
                     "the route (and the drawdown) differs.")
    if horizon > len(r):
        notes.append(f"Horizon ({horizon} bars) is longer than the history ({len(r)} bars), so historical returns "
                     "are reused within each path.")
    return MonteCarloResult(
        method=method, n_paths=n_paths, horizon=horizon, block=block if method == "block_bootstrap" else None,
        seed=seed, periods=periods, initial_capital=float(initial_capital), history_length=len(r),
        percentiles={p: bands[i] for i, p in enumerate(PERCENTILES)}, sample_paths=samples, sample_ranks=ranks,
        terminal=stats["terminal"], cagr=stats["cagr"], max_drawdown=stats["max_drawdown"], notes=notes)
