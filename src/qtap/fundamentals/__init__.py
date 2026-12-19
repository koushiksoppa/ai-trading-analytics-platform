"""Company fundamentals from the DalalOS REST API.

* Phase 1, data: :class:`DalalOSClient` (``DalalOSClient.from_settings()`` reads ``DALALOS_*``).
* Phase 2, analytics: :func:`analyze` and the functions in :mod:`qtap.fundamentals.analytics`,
  returning :class:`MetricResult` objects. Deterministic, no I/O.

Peer comparison, the dashboard page and the AI agent are later phases.
"""

from qtap.fundamentals.analytics import FundamentalAnalysis, analyze, classify_company
from qtap.fundamentals.cache import ResponseCache
from qtap.fundamentals.client import DalalOSClient, normalise_symbol
from qtap.fundamentals.exceptions import DalalOSError
from qtap.fundamentals.metrics import MetricResult
from qtap.fundamentals.models import CompanyProfile, Financials, Shareholding

__all__ = ["CompanyProfile", "DalalOSClient", "DalalOSError", "Financials", "FundamentalAnalysis", "MetricResult",
           "ResponseCache", "Shareholding", "analyze", "classify_company", "normalise_symbol"]
