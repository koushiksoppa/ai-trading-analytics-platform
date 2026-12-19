"""Corporate-action filtering, dividend timelines and peer compatibility (deterministic, no I/O).

Nothing here interprets an undocumented field: split and bonus ratios stay as the reported
``ratio_text``, dividend amounts are rupees per share only because DalalOS documents them so, and
no dividend yield or adjusted price is derived.
"""

from datetime import date

from pydantic import BaseModel, Field

from qtap.fundamentals.models import (CORPORATE_ACTION_TYPES, PEER_METRICS, CorporateAction, Dividend, PeerRow,
                                      Peers)

# metrics that DalalOS computes from trailing-twelve-month figures: comparable only on the same ttm_basis
TTM_DEPENDENT = {"revenue_ttm", "net_income_ttm", "net_margin", "pe", "roe", "roa", "roce"}


def filter_actions(actions: list[CorporateAction], types=None, start: date | None = None,
                   end: date | None = None) -> list[CorporateAction]:
    """Actions of the given event types whose ex-date lies in [start, end], newest first.

    With a date filter, actions without an ex-date are left out (their timing is unknown).
    """
    wanted = {t.lower() for t in types} if types else None
    if wanted and not wanted <= set(CORPORATE_ACTION_TYPES):
        raise ValueError(f"unknown action types: {sorted(wanted - set(CORPORATE_ACTION_TYPES))}")
    out = []
    for a in actions:
        if wanted is not None and (a.event_type or "").lower() not in wanted:
            continue
        if start or end:
            if a.ex_date is None or (start and a.ex_date < start) or (end and a.ex_date > end):
                continue
        out.append(a)
    return sorted(out, key=lambda a: (a.ex_date is not None, a.ex_date or date.min), reverse=True)


def dividend_timeline(dividends: list[Dividend]) -> list[Dividend]:
    """Dividends with a reported per-share amount and ex-date, oldest first (others are not plotted)."""
    return sorted((d for d in dividends if d.amount_status == "ok" and d.ex_date), key=lambda d: d.ex_date)


class PeerComparison(BaseModel):
    """One peer row with the metrics that may be compared with the query company."""

    row: PeerRow
    basis: str                                   # same | different | not_reported
    comparable: dict[str, float | None] = Field(default_factory=dict)
    withheld: dict[str, str] = Field(default_factory=dict)   # metric -> reason it is not shown


def compare_peers(peers: Peers) -> list[PeerComparison]:
    """Every row, query company first. TTM-based metrics are withheld when the TTM basis differs from (or
    cannot be matched to) the query company's; a null metric keeps DalalOS's own reason."""
    query = peers.query_row
    out = []
    for row in sorted(peers.rows, key=lambda r: not r.is_query):
        if query is None or not row.ttm_basis or not query.ttm_basis:
            basis = "not_reported"
        else:
            basis = "same" if row.ttm_basis == query.ttm_basis else "different"
        comp = PeerComparison(row=row, basis=basis)
        for metric in PEER_METRICS:
            value = row.metrics.get(metric)
            if metric in TTM_DEPENDENT and basis != "same" and not row.is_query:
                comp.withheld[metric] = ("TTM basis differs from the query company" if basis == "different"
                                         else "TTM basis not reported, so it cannot be matched")
                comp.comparable[metric] = None
            elif value is None:
                reason = row.null_reason_texts.get(metric) or row.null_reasons.get(metric)
                comp.withheld[metric] = str(reason) if reason else (
                    "unresolved value shape" if metric in row.unresolved else "not reported")
                comp.comparable[metric] = None
            else:
                comp.comparable[metric] = value
        out.append(comp)
    return out
