"""BSE corporate events provider adapter."""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import structlog

from src.data.providers.base import CorporateEventsProvider
from src.data.scrapers.bse import BSEScraper, extract_dividend_amount

logger = structlog.get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")


def _parse_event_date(val: Any) -> date | None:
    """Normalize event date values (datetime, date, or ISO string) into a date."""
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text).date()
        except ValueError:
            pass
        try:
            return datetime.strptime(text[:10], "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


class BSEEventsAdapter(CorporateEventsProvider):
    """Adapter wrapping BSE corporate announcements behind CorporateEventsProvider interface."""

    def __init__(
        self,
        scraper: BSEScraper | None = None,
        scrip_cache_path: str | Path | None = None,
    ) -> None:
        self.scraper = scraper
        self._owns_scraper = scraper is None
        self._scrip_cache_path = Path(scrip_cache_path) if scrip_cache_path is not None else None

    async def __aenter__(self) -> BSEEventsAdapter:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def _get_scraper(self) -> BSEScraper:
        if self.scraper is None:
            self.scraper = BSEScraper(scrip_cache_path=self._scrip_cache_path)
        return self.scraper

    async def close(self) -> None:
        """Close underlying scraper if owned."""
        if self._owns_scraper and self.scraper is not None:
            await self.scraper.close()
            self.scraper = None

    async def get_corporate_events(
        self,
        symbol: str,
        days_back: int = 30,
        reference_date: date | datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch corporate announcements and events within the lookback window (plus future scheduled dates)."""
        clean_symbol = symbol.strip().upper()
        scraper = await self._get_scraper()

        ref_d = (
            reference_date.date()
            if isinstance(reference_date, datetime)
            else (reference_date or datetime.now(IST).date())
        )
        cutoff_d = ref_d - timedelta(days=max(0, days_back))

        try:
            if hasattr(scraper, "get_corporate_events"):
                events = await scraper.get_corporate_events(clean_symbol, limit=max(20, days_back))
            elif hasattr(scraper, "get_announcements"):
                events = await scraper.get_announcements(clean_symbol, days_back=days_back)
            else:
                events = []

            results: list[dict[str, Any]] = []
            for ev in events:
                if dataclasses.is_dataclass(ev):
                    data = dataclasses.asdict(ev)
                elif isinstance(ev, dict):
                    data = dict(ev)
                else:
                    data = {
                        "title": getattr(ev, "title", ""),
                        "category": getattr(ev, "category", ""),
                        "description": getattr(ev, "description", ""),
                        "date": getattr(ev, "date", None),
                        "url": getattr(ev, "url", ""),
                        "symbol": getattr(ev, "symbol", clean_symbol),
                        "source": getattr(ev, "source", "bse"),
                        "dividend_amount": getattr(ev, "dividend_amount", None),
                    }

                ev_date = _parse_event_date(data.get("date"))
                # Retain events within [cutoff_d, ref_d] and future scheduled ex-dates (> ref_d)
                if ev_date is not None and ev_date < cutoff_d:
                    continue

                if data.get("dividend_amount") is None:
                    combined = f"{data.get('title', '')} {data.get('description', '')}".strip()
                    div_amt = extract_dividend_amount(combined)
                    if div_amt is not None:
                        data["dividend_amount"] = div_amt

                if data.get("date") is not None and hasattr(data["date"], "isoformat"):
                    data["date"] = data["date"].isoformat()
                elif data.get("date") is not None and hasattr(data["date"], "strftime"):
                    data["date"] = data["date"].strftime("%Y-%m-%d")

                results.append(data)
            return results
        except Exception as e:
            logger.exception("bse_events_fetch_error", symbol=clean_symbol, error=str(e))
            return []
