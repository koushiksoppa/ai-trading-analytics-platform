"""Company fundamentals from the DalalOS REST API (phase 1: API foundation).

Public entry point: :class:`DalalOSClient` (``DalalOSClient.from_settings()`` reads
``DALALOS_*`` settings). Valuation, peer comparison, the dashboard page and the AI agent
are later phases.
"""

from qtap.fundamentals.cache import ResponseCache
from qtap.fundamentals.client import DalalOSClient, normalise_symbol
from qtap.fundamentals.exceptions import DalalOSError
from qtap.fundamentals.models import CompanyProfile, Financials, Shareholding

__all__ = ["CompanyProfile", "DalalOSClient", "DalalOSError", "Financials", "ResponseCache", "Shareholding",
           "normalise_symbol"]
