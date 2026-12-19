"""BSE India corporate announcements scraper."""

from __future__ import annotations

import csv
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import structlog

log = structlog.get_logger()

IST = ZoneInfo("Asia/Kolkata")

BSE_API_URL = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
BSE_ANN_BASE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive"
BSE_BHAV_URL = "https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{date}_F_0000.CSV"

_CACHE_DIR = Path(__file__).resolve().parents[3] / "data"
_SCRIP_CACHE_FILE = _CACHE_DIR / "bse_scrip_codes.json"
_CACHE_MAX_AGE_SECS = 7 * 24 * 60 * 60  # 1 week

# ── Dynamic scrip code mapping ───────────────────────────────────────────────

_symbol_to_scrip: dict[str, str] = {}
_scrip_loaded = False


async def _load_scrip_codes(cache_file: Path | None = None) -> dict[str, str]:
    """Load BSE scrip code mapping from cache or fetch asynchronously from BSE bhav copy."""
    global _symbol_to_scrip, _scrip_loaded

    if cache_file is not None:
        data = _read_scrip_cache(cache_file)
        if data is None:
            data = await _fetch_bse_scrip_codes()
            if data:
                _write_scrip_cache(data, cache_file)
        return data or {}

    if _scrip_loaded:
        return _symbol_to_scrip

    data = _read_scrip_cache(_SCRIP_CACHE_FILE)
    if data is None:
        data = await _fetch_bse_scrip_codes()
        if data:
            _write_scrip_cache(data, _SCRIP_CACHE_FILE)

    if data:
        _symbol_to_scrip = data
        log.debug("scrip_codes_loaded", count=len(_symbol_to_scrip))
    else:
        log.warning("scrip_codes_unavailable")

    _scrip_loaded = True
    return _symbol_to_scrip


def _read_scrip_cache(cache_file: Path = _SCRIP_CACHE_FILE) -> dict[str, str] | None:
    """Read cached scrip code mapping if fresh enough."""
    try:
        if not cache_file.exists():
            return None
        age = time.time() - cache_file.stat().st_mtime
        if age > _CACHE_MAX_AGE_SECS:
            return None
        return json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        log.debug("scrip_cache_read_failed", exc_info=True)
        return None


def _write_scrip_cache(data: dict[str, str], cache_file: Path = _SCRIP_CACHE_FILE) -> None:
    """Write scrip code mapping to cache."""
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        log.debug("scrip_cache_write_failed", exc_info=True)


async def _fetch_bse_scrip_codes(days_to_probe: int = 7) -> dict[str, str]:
    """Fetch BSE bhav copy CSV asynchronously to build ticker symbol -> scrip code mapping.

    The bhav copy CSV has columns including:
    - FinInstrmId: BSE scrip code (e.g. "500325")
    - TckrSymb: Ticker symbol (e.g. "RELIANCE")
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    }

    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers=headers,
    ) as client:
        # Try today and a few previous days (weekends/holidays may not have data)
        for days_back in range(days_to_probe):
            dt = datetime.now(IST) - timedelta(days=days_back)
            date_str = dt.strftime("%Y%m%d")
            url = BSE_BHAV_URL.format(date=date_str)

            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue

                # Check it's actually CSV, not an HTML/WAF error page (case-insensitive, BOM-safe)
                body_prefix = resp.text.lstrip("\ufeff \t\r\n")[:64].lower()
                if body_prefix.startswith(("<!doctype", "<html", "<head", "<script")):
                    continue

                reader = csv.DictReader(io.StringIO(resp.text.lstrip("\ufeff")))
                result: dict[str, str] = {}
                for row in reader:
                    ticker = (row.get("TckrSymb") or "").strip().upper()
                    scrip = (row.get("FinInstrmId") or "").strip()
                    if ticker and scrip and scrip.isdigit():
                        result[ticker] = scrip

                if result:
                    log.info("bhav_copy_fetched", count=len(result), date=date_str)
                    return result

            except Exception:
                log.debug("bhav_copy_fetch_failed", date=date_str, exc_info=True)
                continue

    log.warning("bhav_copy_unavailable")
    return {}


async def get_scrip_code(symbol: str, cache_file: Path | None = None) -> str:
    """Resolve an NSE/BSE ticker symbol to a BSE scrip code.

    Falls back to returning the symbol itself if not found.
    """
    mapping = await _load_scrip_codes(cache_file=cache_file)
    return mapping.get(symbol.strip().upper(), symbol)


# ── Data model & classification ──────────────────────────────────────────────


@dataclass
class CorporateEvent:
    """A corporate event/announcement from BSE."""

    title: str
    category: str
    description: str
    url: str
    date: datetime | None
    symbol: str
    source: str = "bse"
    dividend_amount: float | None = None


# Category classification keywords (specific corporate actions checked before generic board_meeting)
_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "dividend": ["dividend", "interim dividend", "final dividend"],
    "merger": ["merger", "amalgamation", "demerger"],
    "acquisition": ["acquisition", "acquired", "takeover"],
    "earnings": [
        "financial results", "quarterly results", "earnings",
        "annual results", "result",
    ],
    "govt_policy": ["regulation", "government", "sebi", "rbi", "policy"],
    "board_meeting": ["board meeting", "board of directors"],
}

# Category display colors for Rich
CATEGORY_COLORS: dict[str, str] = {
    "board_meeting": "yellow",
    "dividend": "green",
    "acquisition": "magenta",
    "merger": "blue",
    "earnings": "cyan",
    "govt_policy": "red",
    "other": "dim",
}


def categorize_event(title: str) -> str:
    """Classify event into a category using keyword matching."""
    title_lower = title.lower()
    for category, keywords in _CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in title_lower:
                return category
    return "other"


_FACE_VALUE_RE = re.compile(
    r"(?:face\s+value(?:\s+of)?|f\.?v\.?(?:\s+of)?|equity\s+shares?\s+of)"
    r"\s*[:\-–—=]?\s*(?:(?:of|is)\s+)?(?:rs\.?|re\.?|inr|₹)?\s*[0-9]+(?:\.[0-9]+)?(?:/-)?(?:\s*each)?",
    re.IGNORECASE,
)
_DIVIDEND_PATTERNS = (
    re.compile(r"(?:rs\.?|inr|₹)\s*([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)", re.IGNORECASE),
    re.compile(r"([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)\s*(?:/-)?\s*per\s+(?:equity\s+)?share", re.IGNORECASE),
)


def extract_dividend_amount(text: str) -> float | None:
    """Extract per-share INR dividend amount from BSE announcement text, ignoring face value."""
    if not text or "dividend" not in text.lower():
        return None
    cleaned = _FACE_VALUE_RE.sub(" ", text)
    for pattern in _DIVIDEND_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            try:
                val = float(match.group(1).replace(",", ""))
                if val > 0:
                    return val
            except ValueError:
                continue
    return None


# ── Scraper ──────────────────────────────────────────────────────────────────


class BSEScraper:
    """Scraper for BSE India corporate announcements."""

    def __init__(self, scrip_cache_path: str | Path | None = None):
        self._scrip_cache_path = Path(scrip_cache_path) if scrip_cache_path is not None else None
        self._client = httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                "Referer": "https://www.bseindia.com/",
                "Accept": "application/json",
            },
        )

    async def __aenter__(self) -> BSEScraper:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()

    async def get_corporate_events(
        self, symbol: str, limit: int = 20
    ) -> list[CorporateEvent]:
        """Fetch corporate events for a specific stock from BSE.

        Args:
            symbol: Stock symbol (e.g., "RELIANCE") or BSE scrip code
            limit: Maximum number of events to return

        Returns:
            List of CorporateEvent objects
        """
        # Resolve symbol to BSE scrip code asynchronously
        scrip = await get_scrip_code(symbol, cache_file=self._scrip_cache_path)

        try:
            params = {
                "pageno": "1",
                "strCat": "-1",
                "strPrevDate": "",
                "strScrip": scrip,
                "strSearch": "P",
                "strToDate": "",
                "strType": "C",
            }
            resp = await self._client.get(BSE_API_URL, params=params)
            resp.raise_for_status()

            data = resp.json()
            table = (data.get("Table") if isinstance(data, dict) else None) or []

            events: list[CorporateEvent] = []
            for row in table[:limit]:
                news_sub = row.get("NEWSSUB", "") or ""
                headline = row.get("HEADLINE", "") or ""
                att_name = row.get("ATTACHMENTNAME", "") or ""
                dt_str = row.get("NEWS_DT", "") or row.get("DT_TM", "") or ""

                # Parse date
                event_date = self._parse_date(dt_str)

                # Build URL to attachment if available
                url = ""
                if att_name:
                    url = f"{BSE_ANN_BASE}/{att_name}"

                title = news_sub or headline
                if not title:
                    continue

                combined_text = f"{news_sub} {headline}".strip()
                events.append(
                    CorporateEvent(
                        title=title.strip(),
                        category=categorize_event(combined_text),
                        description=headline.strip(),
                        url=url,
                        date=event_date,
                        symbol=symbol.upper(),
                        dividend_amount=extract_dividend_amount(combined_text),
                    )
                )

            return events

        except httpx.HTTPStatusError as e:
            log.error("bse_api_http_error", symbol=symbol, status_code=e.response.status_code)
            return []
        except Exception:
            log.exception("bse_api_error", symbol=symbol)
            return []

    @staticmethod
    def _parse_date(dt_str: str) -> datetime | None:
        """Parse date string from BSE API response."""
        if not dt_str:
            return None
        # BSE returns dates like "2026-01-29T19:46:42.323"
        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%d/%m/%Y %H:%M:%S",
            "%d-%b-%Y %H:%M:%S",
            "%d/%m/%Y",
            "%d-%b-%Y",
        ):
            try:
                return datetime.strptime(dt_str.strip(), fmt)
            except ValueError:
                continue
        return None
