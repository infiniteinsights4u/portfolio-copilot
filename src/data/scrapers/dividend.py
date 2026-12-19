"""Shared per-share dividend amount extraction.

Consolidates the face-value / aggregate-payout / currency-context parsing rules
so that ``src/data/scrapers/bse.py`` (event extraction) and
``src/risk/risk_guard.py`` (corporate-action blackout) can never diverge on how
a dividend amount is interpreted. The critical invariant: aggregate payouts
("Rs. 500 crore", "Rs. 25 lakh") and face values ("Rs. 10/- each", "face value
of Rs. 2") must NEVER be mistaken for a per-share dividend amount.
"""

from __future__ import annotations

import math
import re

_CURRENCY_PREFIX = r"(?<![a-z])(?:₹|rs\.?|re\.|inr)"

_FV_LABEL = r"(?:(?:face|nominal|paid(?:[\s-]+up)?)[\s-]+value\b|(?<!\w)f\.?\s*v(?:\.|(?!\w)))"
_FV_PREFIX_BODY = (
    rf"{_FV_LABEL}(?:\s+per\s+(?:equity\s+)?share)?\s*"
    rf"(?:of|is|@|:|-|=)?\s*"
    rf"(?:{_CURRENCY_PREFIX}\s*)?[\d,]+(?:\.\d+)?(?:/-)?"
    rf"(?:\s*(?:per\s+(?:equity\s+)?share|each))?"
)
_FACE_VALUE_PAREN_PREFIX_RE = re.compile(
    rf"(?:"
    rf"(?:shares?\s+of\s+(?:{_CURRENCY_PREFIX}\s*)?[\d,]+(?:\.\d+)?(?:/-)?(?:\s+per\s+(?:equity\s+)?share)?(?:\s+(?:each|of|with))*\s*)"
    rf"|"
    rf"(?:{_CURRENCY_PREFIX}\s*[\d,]+(?:\.\d+)?(?:/-)?\s+(?:each|with)(?:\s+(?:each|of|with))*\s*)"
    rf")?"
    rf"\(\s*{_FV_PREFIX_BODY}\s*\)",
    re.IGNORECASE,
)
_FACE_VALUE_SUFFIX_RE = re.compile(
    rf"(?:"
    rf"{_CURRENCY_PREFIX}\s*[\d,]+(?:\.\d+)?(?:/-)?"
    rf"(?:"
    rf"(?:\s+(?:each|of|with))*\s*\(\s*{_FV_LABEL}\s*\)"
    rf"|(?:\s+(?:each|with))*\s+{_FV_LABEL}"
    rf"|(?:\s+of\s+{_FV_LABEL}(?!\s*(?:of|is|@|:|-|=)?\s*(?:{_CURRENCY_PREFIX}\s*)?[\d,]))"
    rf")"
    rf"|"
    rf"(?:{_CURRENCY_PREFIX}\s*)?[\d,]+(?:\.\d+)?(?:/-)?\s+per\s+(?:equity\s+)?share\s*\(\s*{_FV_LABEL}\s*\)"
    rf")",
    re.IGNORECASE,
)
_FACE_VALUE_PREFIX_RE = re.compile(
    _FV_PREFIX_BODY,
    re.IGNORECASE,
)
_AGGREGATE_PAYOUT_RE = re.compile(
    rf"{_CURRENCY_PREFIX}\s*[\d,]+(?:\.\d+)?(?:/-)?\s*(?:crores?|crs?|lakhs?|lacs?|millions?|mns?|billions?|bns?)\b\.?",
    re.IGNORECASE,
)
_DIVIDEND_CONTEXT_RE = re.compile(
    rf"dividend[^₹\d\n]{{0,30}}?{_CURRENCY_PREFIX}\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PER_SHARE_RE = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(?:/-)?\s*per\s+(?:equity\s+)?share",
    re.IGNORECASE,
)
_CURRENCY_AMOUNT_RE = re.compile(
    rf"{_CURRENCY_PREFIX}\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def clean_payout_text(text: str) -> str:
    """Strip face-value mentions and aggregate payout amounts from text."""
    # Pass 1: Strip parenthesized prefix face values (and preceding share/each FV)
    cleaned = _FACE_VALUE_PAREN_PREFIX_RE.sub(" ", text)
    # Pass 2: Strip suffix face values before unparenthesized prefix FV so
    # e.g. "Rs. 10/- face value: Rs. 5/- per share" does not swallow Rs. 5/-.
    cleaned = _FACE_VALUE_SUFFIX_RE.sub(" ", cleaned)
    # Pass 3: Strip remaining unparenthesized prefix face values.
    cleaned = _FACE_VALUE_PREFIX_RE.sub(" ", cleaned)
    # Pass 4: Strip aggregate crore/lakh/million/billion payouts.
    return _AGGREGATE_PAYOUT_RE.sub(" ", cleaned)


def extract_dividend_amount(
    text: str,
    *,
    require_dividend_keyword: bool = True,
) -> float | None:
    """Extract the per-share INR dividend amount from announcement text.

    Strips face-value and aggregate-payout noise first, then prefers a
    dividend-context currency match, falling back to an explicit
    "per share" match, and finally any currency amount in the cleaned text.

    Args:
        text: Raw announcement text.
        require_dividend_keyword: When True (default) return None unless the
            text mentions "dividend". The BSE scraper gates on the keyword
            before calling; RiskGuard calls with False because it has already
            classified the event as dividend-related.

    Returns:
        A positive finite per-share amount, or None when no amount found.
    """
    if not text:
        return None
    if require_dividend_keyword and "dividend" not in text.lower():
        return None

    cleaned = clean_payout_text(text)

    match = _DIVIDEND_CONTEXT_RE.search(cleaned) or _PER_SHARE_RE.search(cleaned) or _CURRENCY_AMOUNT_RE.search(cleaned)
    if match is None:
        return None
    try:
        val = float(match.group(1).replace(",", "").strip())
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val
