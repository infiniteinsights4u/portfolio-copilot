"""Screener.in provider adapter with quarterly SQLite caching, concurrency=1, and >=2.5s pacing."""

from __future__ import annotations

import asyncio
import dataclasses
import math
import time
from datetime import UTC, datetime, timedelta

import httpx
import structlog

from src.config.settings import get_settings
from src.data.providers.base import FundamentalDataProvider
from src.data.scrapers.screener import FundamentalData, ScreenerScraper
from src.storage.ledger import SQLiteLedger

logger = structlog.get_logger(__name__)

COOLDOWN_CACHE_KEY = "__SCREENER_COOLDOWN__"
DEFAULT_COOLDOWN_SECONDS = 4 * 3600.0
STALE_SCHEMA_ERROR = "Fundamentals Stale — Manual Review"


class ScreenerRateLimitError(Exception):
    """Raised when Screener.in responds with HTTP 429 or repeated 403."""


class ScreenerAdapter(FundamentalDataProvider):
    """Adapter wrapping Screener.in behind FundamentalDataProvider with rate-limits and caching.

    Enforces:
    1. SQLite quarterly cache lookup first (30-90 day TTL).
    2. Concurrency = 1 via asyncio.Lock.
    3. Pacing >= 2.5s between consecutive outbound requests.
    4. Exponential backoff + SQLite-persisted multi-hour cooldown on HTTP 403 / 429.
    5. Fail-closed schema validation (never caches all-zero broken HTML parses).
    """

    def __init__(
        self,
        ledger: SQLiteLedger | None = None,
        scraper: ScreenerScraper | None = None,
        min_pacing_seconds: float = 2.5,
        default_ttl_days: int = 60,
        max_retries: int = 3,
        initial_backoff_seconds: float = 5.0,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self.ledger = ledger if ledger is not None else SQLiteLedger(get_settings().db_path)
        self.scraper = scraper
        self._owns_scraper = scraper is None
        self.min_pacing_seconds = min_pacing_seconds
        self.default_ttl_days = default_ttl_days
        self.max_retries = max_retries
        self.initial_backoff_seconds = initial_backoff_seconds
        self.cooldown_seconds = cooldown_seconds

        self._lock = asyncio.Lock()
        self._last_request_time: float = 0.0

    @staticmethod
    def _is_valid_fundamentals(data: FundamentalData) -> bool:
        """Fail-closed check ensuring at least one core numeric ratio/price is > 0."""
        return any(
            float(v or 0.0) > 0.0
            for v in (
                data.market_cap,
                data.current_price,
                data.pe_ratio,
                data.roe,
                data.roce,
                data.pb_ratio,
                data.book_value,
            )
        )

    def _get_active_cooldown_until(self) -> datetime | None:
        """Read persisted cooldown window from SQLite if still active."""
        payload = self.ledger.get_screener_cache(COOLDOWN_CACHE_KEY)
        if not isinstance(payload, dict):
            return None
        raw_until = payload.get("cooldown_until")
        if not isinstance(raw_until, str) or not raw_until:
            return None
        try:
            until = datetime.fromisoformat(raw_until)
        except ValueError:
            return None
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        if until > datetime.now(UTC):
            return until
        return None

    def _persist_cooldown(self, reason: str, status_code: int | None = None) -> datetime | None:
        """Persist a multi-hour rate-limit cooldown in SQLite."""
        if self.cooldown_seconds <= 0:
            return None
        until = datetime.now(UTC) + timedelta(seconds=self.cooldown_seconds)
        ttl_days = max(1, math.ceil(self.cooldown_seconds / 86400.0))
        self.ledger.set_screener_cache(
            symbol=COOLDOWN_CACHE_KEY,
            data={
                "cooldown_until": until.isoformat(),
                "reason": reason,
                "status_code": status_code,
            },
            ttl_days=ttl_days,
        )
        logger.warning(
            "screener_cooldown_persisted",
            cooldown_until=until.isoformat(),
            status_code=status_code,
            reason=reason,
        )
        return until

    async def _get_scraper(self) -> ScreenerScraper:
        if self.scraper is None:
            # Pass the adapter's pacing budget to the scraper so the
            # consolidated→standalone fallback GET is also paced.
            self.scraper = ScreenerScraper(fallback_delay_seconds=self.min_pacing_seconds)
        return self.scraper

    async def close(self) -> None:
        """Close underlying scraper if owned."""
        if self._owns_scraper and self.scraper is not None:
            await self.scraper.close()
            self.scraper = None

    async def _enforce_pacing(self) -> None:
        """Ensure at least min_pacing_seconds have elapsed since previous request."""
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if elapsed < self.min_pacing_seconds:
            wait_time = self.min_pacing_seconds - elapsed
            logger.info("screener_pacing_wait", wait_seconds=round(wait_time, 2))
            await asyncio.sleep(wait_time)
        self._last_request_time = time.monotonic()

    async def get_fundamentals(self, symbol: str, force_refresh: bool = False) -> FundamentalData:
        """Fetch fundamental data with cache-first lookup and paced web scraping."""
        clean_symbol = symbol.strip().upper()

        # 1. Check SQLite quarterly cache first
        if not force_refresh:
            cached_dict = self.ledger.get_screener_cache(clean_symbol)
            if cached_dict:
                logger.info("screener_cache_hit", symbol=clean_symbol)
                # Filter dictionary keys to match FundamentalData fields
                valid_fields = {f.name for f in dataclasses.fields(FundamentalData)}
                filtered_data = {k: v for k, v in cached_dict.items() if k in valid_fields}
                return FundamentalData(**filtered_data)

        # 2. Cache miss: serialize outbound calls with concurrency = 1
        async with self._lock:
            # Re-check cache inside lock in case another coroutine just populated it
            if not force_refresh:
                cached_dict = self.ledger.get_screener_cache(clean_symbol)
                if cached_dict:
                    valid_fields = {f.name for f in dataclasses.fields(FundamentalData)}
                    filtered_data = {k: v for k, v in cached_dict.items() if k in valid_fields}
                    return FundamentalData(**filtered_data)

            # Enforce persisted multi-hour cooldown before making any outbound call
            cooldown_until = self._get_active_cooldown_until()
            if cooldown_until is not None:
                logger.warning(
                    "screener_cooldown_active",
                    symbol=clean_symbol,
                    cooldown_until=cooldown_until.isoformat(),
                )
                raise ScreenerRateLimitError(
                    f"Screener cooldown active until {cooldown_until.isoformat()} for {clean_symbol}"
                )

            # Enforce >= 2.5s pacing
            await self._enforce_pacing()

            scraper = await self._get_scraper()
            backoff = self.initial_backoff_seconds

            for attempt in range(1, self.max_retries + 1):
                try:
                    logger.info("screener_scraping_fundamentals", symbol=clean_symbol, attempt=attempt)
                    data = await scraper.get_fundamentals(clean_symbol)

                    # Check for rate limit error in data
                    if data.error and ("429" in data.error or "403" in data.error):
                        if attempt < self.max_retries:
                            logger.warning(
                                "screener_rate_limit_backoff",
                                symbol=clean_symbol,
                                attempt=attempt,
                                backoff_seconds=backoff,
                                error=data.error,
                            )
                            await asyncio.sleep(backoff)
                            backoff *= 2.0
                            await self._enforce_pacing()
                            continue
                        status_code = 429 if "429" in data.error else 403
                        self._persist_cooldown(data.error, status_code=status_code)
                        raise ScreenerRateLimitError(f"Screener rate limited on {clean_symbol}: {data.error}")

                    if data.error:
                        return data

                    # Fail-closed HTML schema validation: never cache all-zero broken scrapes
                    if not self._is_valid_fundamentals(data):
                        logger.warning("screener_schema_breakage", symbol=clean_symbol)
                        data.error = STALE_SCHEMA_ERROR
                        return data

                    # Successful and valid: store in SQLite cache
                    data_dict = dataclasses.asdict(data)
                    self.ledger.set_screener_cache(
                        symbol=clean_symbol,
                        data=data_dict,
                        ttl_days=self.default_ttl_days,
                    )
                    logger.info("screener_data_cached", symbol=clean_symbol, ttl_days=self.default_ttl_days)
                    return data

                except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    if status_code in (403, 429):
                        if attempt < self.max_retries:
                            logger.warning(
                                "screener_http_error_backoff",
                                status=status_code,
                                attempt=attempt,
                                backoff_seconds=backoff,
                            )
                            await asyncio.sleep(backoff)
                            backoff *= 2.0
                            await self._enforce_pacing()
                            continue
                        self._persist_cooldown(str(exc), status_code=status_code)
                        raise ScreenerRateLimitError(
                            f"Screener rate limited on {clean_symbol}: HTTP {status_code}"
                        ) from exc
                    raise

            return FundamentalData(symbol=clean_symbol, error=f"Max retries exceeded for {clean_symbol}")
