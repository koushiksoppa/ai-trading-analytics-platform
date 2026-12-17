"""Grounding check: does every number in an LLM answer come from a tool?

The model is instructed to quote only tool outputs. This module verifies
that afterwards. It extracts the numbers stated in the answer and matches
each against the numeric values present in this run's tool outputs, allowing
for rounding and for fractions written as percentages (0.1834 -> 18.3%).
Numbers it cannot match are reported so the UI can flag them. Nothing is
silently rewritten.

Deliberately ignored: dates, small integers (<= 12, e.g. "3 strategies",
list numbering), four-digit years and window labels such as "52-week" or
"21d". These carry little risk and would make the check noisy.

The check catches invented figures. It does not prove an answer correct: a
low-precision number can coincidentally match an unrelated tool value.
"""

import math
import re

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
TICKER_RE = re.compile(r"\b[A-Z][A-Z0-9&-]*\.[A-Z]{1,3}\b|\^[A-Z0-9]+")
WINDOW_LABEL_RE = re.compile(r"(-|\s)?(day|week|month|year|bar)s?\b|[dwmy]\b", re.I)
# a number glued to letters (hex ids, "21d", "1e5") is not a stated figure, so it never matches
NUMBER_RE = re.compile(r"(?<![\w.])(-|−)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s*(%|bps\b|x\b)|(?!\w))")


def _source_numbers(obj, out: list):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _source_numbers(v, out)
            _source_numbers_from_text(str(k), out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _source_numbers(v, out)
    elif isinstance(obj, str):
        _source_numbers_from_text(obj, out)


def _source_numbers_from_text(text: str, out: list):
    for m in NUMBER_RE.finditer(DATE_RE.sub(" ", text)):
        sign, whole, frac, unit = m.groups()
        v = float((whole + (frac or "")).replace(",", ""))
        out.append(-v if sign else v)


def extract_claims(answer: str) -> list[dict]:
    text = TICKER_RE.sub(" ", DATE_RE.sub(" ", answer))
    claims = []
    for m in NUMBER_RE.finditer(text):
        sign, whole, frac, unit = m.groups()
        value = float((whole + (frac or "")).replace(",", ""))
        if not frac and not unit and (value <= 12 or 1900 <= value <= 2100):
            continue
        if not unit and WINDOW_LABEL_RE.match(text, m.end()):
            continue
        decimals = len(frac) - 1 if frac else 0
        claims.append({"text": m.group(0).strip(), "value": -value if sign else value,
                       "decimals": decimals, "unit": unit})
    return claims


def _matches(claim: dict, sources: list[float]) -> bool:
    """True if some source value, shown at the answer's precision, equals the claim.

    Signs are compared loosely ("a drawdown of 34.4%" for -0.344 is correct).
    """
    v = abs(claim["value"])
    tol = 0.5 * 10 ** (-claim["decimals"]) + 1e-9
    scales = [1.0]                      # value quoted as-is (e.g. Sharpe 0.74)
    if claim["unit"] == "%":
        scales.append(100.0)            # fraction quoted as a percentage (0.183 -> 18.3%)
    elif claim["unit"] == "bps":
        scales.append(1e4)
    return any(abs(abs(s) * k - v) <= tol for s in sources for k in scales)


def check_grounding(answer: str, tool_outputs: list[dict], extra_sources: list = ()) -> dict:
    sources: list[float] = []
    for o in tool_outputs:
        _source_numbers(o, sources)
    for e in extra_sources:
        _source_numbers(e, sources)
    claims = extract_claims(answer)
    ungrounded = [c["text"] for c in claims if not _matches(c, sources)]
    return {"numbers_checked": len(claims), "ungrounded_numbers": ungrounded, "grounded": not ungrounded}
