"""Unit tests for Phase 2 components.

Verifies:
1. NSE sec_bhavdata_full DATE1 validation, mismatch rejection, and UDiFF ISIN join.
2. Zerodha /instruments daily post-8:30 AM IST cache and (exchange, tradingsymbol) tick-size lookup.
3. ScreenerAdapter quarterly SQLite caching, concurrency=1, >=2.5s pacing, and 429 backoff.
4. Clean-room technical indicators: Wilder RSI(14) pullback-curl, Wilder ATR(14), GMMA ribbons, Heikin-Ashi.
5. TechnicalDipAgent LangGraph node execution and output schema.
"""

from __future__ import annotations

import asyncio
import io
import zipfile
from datetime import date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pandas as pd
import pytest

from src.agents.workflows.stock_events import StockEventsAgent
from src.agents.workflows.technical_dip_agent import (
    TechnicalDipState,
    create_technical_dip_graph,
    evaluate_technical_dip_node,
)
from src.config.settings import get_settings, reset_settings
from src.data.bhavcopy import (
    BhavcopyDateMismatchError,
    BhavcopyLoader,
    fetch_backtest_ohlcv,
    join_bhavcopy_with_udiff,
    normalize_date,
    parse_bhavcopy_csv,
    parse_udiff_bhavcopy_csv,
)
from src.data.instruments_cache import (
    DEFAULT_TICK_SIZE,
    IST,
    InstrumentsCache,
    is_cache_fresh,
    parse_instruments_csv,
)
from src.data.providers.base import CorporateEventsProvider
from src.data.providers.bse_adapter import BSEEventsAdapter
from src.data.providers.screener_adapter import (
    COOLDOWN_CACHE_KEY,
    STALE_SCHEMA_ERROR,
    ScreenerAdapter,
    ScreenerRateLimitError,
)
from src.data.scrapers.bse import (
    BSEScraper,
    CorporateEvent,
    extract_dividend_amount,
)
from src.data.scrapers.screener import FundamentalData, ScreenerScraper
from src.storage.ledger import SQLiteLedger
from src.technicals.dip_scanner import (
    TechnicalDipScanner,
    calculate_gmma,
    calculate_heikin_ashi,
    calculate_wilder_atr,
    calculate_wilder_rsi,
)


@pytest.fixture(autouse=True)
def _offline_symbol_tools(monkeypatch, tmp_path):
    """Ensure symbol_tools never hits NSE HTTP or writes repo data/ during tests."""
    import src.agents.tools.symbol_tools as st

    monkeypatch.setattr(st, "_fetch_nse_equity_list", dict)
    monkeypatch.setattr(st, "_CACHE_FILE", tmp_path / "nse_symbols.json")
    monkeypatch.setattr(st, "_nse_loaded", False)
    st._nse_symbols.clear()
    st._nse_name_to_symbol.clear()


# =====================================================================
# 1. Bhavcopy and UDiFF Tests
# =====================================================================


class TestBhavcopyLoader:
    """Verify Bhavcopy CSV parsing, DATE1 rejection, and UDiFF ISIN join."""

    SAMPLE_BHAVDATA = """SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER
    INFY, EQ, 21-Nov-2024, 1850.00, 1860.00, 1875.00, 1845.00, 1870.00, 1868.50, 1862.10, 1500000, 27931.5, 45000, 950000, 63.33
    TCS, EQ, 21-Nov-2024, 4100.00, 4120.00, 4150.00, 4090.00, 4135.00, 4140.00, 4125.00, 800000, 33000.0, 30000, 520000, 65.00
    """

    SAMPLE_UDIFF = """TckrSymb, SctySrs, ISIN, OpnPric, HghPric, LwPric, ClsPric
    INFY, EQ, INE009A01021, 1860.00, 1875.00, 1845.00, 1868.50
    TCS, EQ, INE467B01029, 4120.00, 4150.00, 4090.00, 4140.00
    """

    def test_date_normalization(self):
        d1 = normalize_date("2024-11-21")
        d2 = normalize_date("21-11-2024")
        d3 = normalize_date("21-Nov-2024")
        assert d1 == date(2024, 11, 21)
        assert d1 == d2 == d3

    def test_bhavcopy_date1_match_success(self):
        df = parse_bhavcopy_csv(self.SAMPLE_BHAVDATA, requested_date="2024-11-21")
        assert len(df) == 2
        assert "SYMBOL" in df.columns
        assert "CLOSE_PRICE" in df.columns
        assert df.loc[df["SYMBOL"] == "INFY", "CLOSE_PRICE"].iloc[0] == 1868.50
        assert df.loc[df["SYMBOL"] == "INFY", "DELIV_PER"].iloc[0] == 63.33

    def test_bhavcopy_date1_mismatch_raises_error(self):
        # Requesting 2024-11-22 when file internal DATE1 is 21-Nov-2024
        with pytest.raises(BhavcopyDateMismatchError, match="Bhavcopy DATE1 mismatch"):
            parse_bhavcopy_csv(self.SAMPLE_BHAVDATA, requested_date="2024-11-22")

    def test_udiff_join_enriches_isin(self):
        bhav_df = parse_bhavcopy_csv(self.SAMPLE_BHAVDATA, requested_date="2024-11-21")
        udiff_df = parse_udiff_bhavcopy_csv(self.SAMPLE_UDIFF)
        merged = join_bhavcopy_with_udiff(bhav_df, udiff_df)

        assert "ISIN" in merged.columns
        infy_isin = merged.loc[merged["SYMBOL"] == "INFY", "ISIN"].iloc[0]
        assert infy_isin == "INE009A01021"
        tcs_isin = merged.loc[merged["SYMBOL"] == "TCS", "ISIN"].iloc[0]
        assert tcs_isin == "INE467B01029"

    def test_normalize_date_datetime_input(self):
        dt = datetime(2024, 11, 21, 14, 30)
        assert normalize_date(dt) == date(2024, 11, 21)
        assert type(normalize_date(dt)) is date

    def test_bhavcopy_full_df_date1_validation(self):
        csv_mixed_dates = """SYMBOL, SERIES, DATE1, CLOSE_PRICE
        INFY, EQ, 21-Nov-2024, 1868.50
        TCS, EQ, 20-Nov-2024, 4140.00
        """
        with pytest.raises(BhavcopyDateMismatchError, match="Bhavcopy DATE1 mismatch"):
            parse_bhavcopy_csv(csv_mixed_dates, requested_date="2024-11-21")

    def test_bhavcopy_series_eq_filter(self):
        csv_multi_series = """SYMBOL, SERIES, DATE1, CLOSE_PRICE
        INFY, EQ, 21-Nov-2024, 1868.50
        BOND1, N1, 21-Nov-2024, 1000.00
        SMESTOCK, SM, 21-Nov-2024, 120.00
        """
        df_eq = parse_bhavcopy_csv(csv_multi_series, requested_date="2024-11-21")
        assert list(df_eq["SYMBOL"]) == ["INFY"]

        df_all = parse_bhavcopy_csv(csv_multi_series, requested_date="2024-11-21", series=None)
        assert len(df_all) == 3

    def test_bhavcopy_rejects_html_waf_response(self):
        html_body = "<!DOCTYPE html><html><body>WAF Blocked</body></html>"
        with pytest.raises(ValueError, match="HTML/WAF"):
            parse_bhavcopy_csv(html_body, requested_date="2024-11-21")

    def test_udiff_traddt_validation_and_empty_join_guard(self):
        udiff_ok = """TradDt, TckrSymb, SctySrs, ISIN
        2024-11-21, INFY, EQ, INE009A01021
        """
        parsed = parse_udiff_bhavcopy_csv(udiff_ok, requested_date="2024-11-21")
        assert len(parsed) == 1

        udiff_stale = """TradDt, TckrSymb, SctySrs, ISIN
        2024-11-20, INFY, EQ, INE009A01021
        """
        with pytest.raises(BhavcopyDateMismatchError, match="UDiFF TradDt mismatch"):
            parse_udiff_bhavcopy_csv(udiff_stale, requested_date="2024-11-21")

        bhav_df = parse_bhavcopy_csv(self.SAMPLE_BHAVDATA, requested_date="2024-11-21")
        merged_empty = join_bhavcopy_with_udiff(bhav_df, pd.DataFrame())
        assert "ISIN" in merged_empty.columns
        assert len(merged_empty) == 2

    @pytest.mark.asyncio
    async def test_fetch_udiff_zip_and_html_guard(self, tmp_path):
        loader = BhavcopyLoader(cache_dir=tmp_path / "bhav")
        udiff_csv = "TradDt,TckrSymb,SctySrs,ISIN\n2024-11-21,INFY,EQ,INE009A01021\n"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("BhavCopy_NSE_CM.csv", udiff_csv)
        zip_bytes = buf.getvalue()

        resp_404 = MagicMock(status_code=404, text="Not found", content=b"", headers={}, url="https://nsearchives.nseindia.com/x.csv")
        resp_zip = MagicMock(
            status_code=200,
            text="",
            content=zip_bytes,
            headers={"content-type": "application/zip"},
            url="https://nsearchives.nseindia.com/x.csv.zip",
        )

        mock_client = AsyncMock()
        mock_client.get.side_effect = [resp_404, resp_zip]
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client

        with patch("src.data.bhavcopy.httpx.AsyncClient", return_value=mock_cm):
            extracted = await loader.fetch_udiff_content(date(2024, 11, 21))
        assert extracted is not None
        assert "INE009A01021" in extracted

        # HTML HTTP 200 on sec_bhavdata_full must raise RuntimeError
        resp_html = MagicMock(
            status_code=200,
            text="<!doctype html><html><body>Access Denied</body></html>",
            headers={"content-type": "text/html"},
        )
        mock_client2 = AsyncMock()
        mock_client2.get.return_value = resp_html
        mock_cm2 = AsyncMock()
        mock_cm2.__aenter__.return_value = mock_client2
        with patch("src.data.bhavcopy.httpx.AsyncClient", return_value=mock_cm2):
            with pytest.raises(RuntimeError, match="HTML/WAF"):
                await loader.fetch_bhavcopy_content(date(2024, 11, 21))

        # HTML HTTP 200 on UDiFF returns None cleanly
        mock_client3 = AsyncMock()
        mock_client3.get.side_effect = [resp_html, resp_html]
        mock_cm3 = AsyncMock()
        mock_cm3.__aenter__.return_value = mock_client3
        with patch("src.data.bhavcopy.httpx.AsyncClient", return_value=mock_cm3):
            assert await loader.fetch_udiff_content(date(2024, 11, 21)) is None

    def test_extract_udiff_text_rejects_zip_without_csv_entry(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("readme.txt", "Not a CSV file at all")
        resp_non_csv_zip = MagicMock(
            status_code=200,
            text="",
            content=buf.getvalue(),
            headers={"content-type": "application/zip"},
            url="https://nsearchives.nseindia.com/x.csv.zip",
        )
        assert BhavcopyLoader._extract_udiff_text(resp_non_csv_zip) is None

    @pytest.mark.asyncio
    async def test_get_eod_bhavcopy_cache_and_join(self, tmp_path):
        loader = BhavcopyLoader(cache_dir=tmp_path / "bhav")
        udiff_csv = "TradDt,TckrSymb,SctySrs,ISIN\n2024-11-21,INFY,EQ,INE009A01021\n2024-11-21,TCS,EQ,INE467B01029\n"

        with (
            patch.object(loader, "fetch_bhavcopy_content", new=AsyncMock(return_value=self.SAMPLE_BHAVDATA)) as m_bhav,
            patch.object(loader, "fetch_udiff_content", new=AsyncMock(return_value=udiff_csv)) as m_udiff,
        ):
            df1 = await loader.get_eod_bhavcopy("2024-11-21")
            assert len(df1) == 2
            assert df1.loc[df1["SYMBOL"] == "INFY", "ISIN"].iloc[0] == "INE009A01021"
            assert m_bhav.await_count == 1
            assert m_udiff.await_count == 1

            # Second call reads from parquet cache
            df2 = await loader.get_eod_bhavcopy("2024-11-21")
            assert len(df2) == 2
            assert m_bhav.await_count == 1

    def test_fetch_backtest_ohlcv_normalizes_index_sorts_and_drops_nan(self):
        # Unnamed index, MultiIndex columns, unsorted dates, and NaN CLOSE row
        idx = pd.to_datetime(["2024-11-22", "2024-11-20", "2024-11-21"])
        cols = pd.MultiIndex.from_tuples([
            ("Open", "INFY.NS"),
            ("High", "INFY.NS"),
            ("Low", "INFY.NS"),
            ("Close", "INFY.NS"),
            ("Volume", "INFY.NS"),
        ])
        raw = pd.DataFrame(
            [
                [1870.0, 1880.0, 1860.0, 1875.0, 1000],
                [1850.0, 1860.0, 1840.0, np.nan, 0],
                [1860.0, 1870.0, 1850.0, 1865.0, 900],
            ],
            index=idx,
            columns=cols,
        )

        mock_yf = MagicMock()
        mock_yf.download.return_value = raw
        with patch.dict("sys.modules", {"yfinance": mock_yf}):
            df = fetch_backtest_ohlcv("INFY", start_date="2024-11-01", end_date="2024-11-25")

        assert "DATE" in df.columns
        assert len(df) == 2
        assert list(df["CLOSE"]) == [1865.0, 1875.0]
        assert list(df["SYMBOL"]) == ["INFY", "INFY"]
        assert df["DATE"].is_monotonic_increasing

        with pytest.raises(ValueError, match="after start_date"):
            fetch_backtest_ohlcv("INFY", start_date="2024-11-25", end_date="2024-11-20")


# =====================================================================
# 2. Instruments Cache Tests
# =====================================================================


class TestInstrumentsCache:
    """Verify daily /instruments master caching and tick-size indexing."""

    SAMPLE_INSTRUMENTS_CSV = """instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange
408065,1594,INFY,INFOSYS,1870.0,,0.0,0.05,1,EQ,NSE,NSE
2953217,11536,TCS,TATA CONSULTANCY SERVICES,4140.0,,0.0,0.05,1,EQ,NSE,NSE
779521,3045,SBIN,STATE BANK OF INDIA,810.0,,0.0,0.10,1,EQ,NSE,NSE
12345,9999,PENNY,PENNY STOCK,24.5,,0.0,0.01,1,EQ,NSE,NSE
"""

    def test_parse_instruments_by_exchange_and_symbol(self):
        mapping = parse_instruments_csv(self.SAMPLE_INSTRUMENTS_CSV)
        assert ("NSE", "INFY") in mapping
        assert ("NSE", "TCS") in mapping
        assert ("NSE", "SBIN") in mapping
        assert ("NSE", "PENNY") in mapping

        assert mapping[("NSE", "INFY")].instrument_token == 408065
        assert mapping[("NSE", "INFY")].tick_size == 0.05
        assert mapping[("NSE", "SBIN")].tick_size == 0.10
        assert mapping[("NSE", "PENNY")].tick_size == 0.01

    def test_cache_freshness_post_830(self, tmp_path):
        cache_file = tmp_path / "instruments.csv"
        cache_file.write_text(self.SAMPLE_INSTRUMENTS_CSV)

        # Case A: Current time is 10:00 AM IST today, file modified at 9:00 AM IST -> Fresh
        now_10am = datetime(2026, 11, 23, 10, 0, tzinfo=IST)
        with patch.object(Path, "stat") as mock_stat:
            # File mtime: 9:00 AM IST today
            mtime_9am = datetime(2026, 11, 23, 9, 0, tzinfo=IST).timestamp()
            mock_stat.return_value.st_mtime = mtime_9am
            assert is_cache_fresh(cache_file, current_dt=now_10am) is True

        # Case B: Current time is 10:00 AM IST today, but file is from 7:00 AM IST today (pre-8:30 AM) -> Stale
        with patch.object(Path, "stat") as mock_stat:
            mtime_7am = datetime(2026, 11, 23, 7, 0, tzinfo=IST).timestamp()
            mock_stat.return_value.st_mtime = mtime_7am
            assert is_cache_fresh(cache_file, current_dt=now_10am) is False

    def test_cache_lookup_helper(self, tmp_path):
        cache = InstrumentsCache(cache_file=tmp_path / "test_instruments.csv")
        cache.load_from_text(self.SAMPLE_INSTRUMENTS_CSV)

        assert cache.get_tick_size("NSE", "INFY") == 0.05
        assert cache.get_tick_size("NSE", "SBIN") == 0.10
        assert cache.get_tick_size("NSE", "PENNY") == 0.01
        # Unknown stock defaults to fallback 0.05
        assert cache.get_tick_size("NSE", "UNKNOWN") == DEFAULT_TICK_SIZE

    def test_cache_freshness_naive_datetime_attached_as_ist(self, tmp_path):
        cache_file = tmp_path / "instruments.csv"
        cache_file.write_text(self.SAMPLE_INSTRUMENTS_CSV, encoding="utf-8")

        # Naive 9:00 AM treated as IST -> vs 8:45 AM IST (Fresh) and 8:15 AM IST (Stale)
        naive_9am = datetime(2026, 11, 23, 9, 0)
        with patch.object(Path, "stat") as mock_stat:
            mock_stat.return_value.st_mtime = datetime(2026, 11, 23, 8, 45, tzinfo=IST).timestamp()
            assert is_cache_fresh(cache_file, current_dt=naive_9am) is True
            mock_stat.return_value.st_mtime = datetime(2026, 11, 23, 8, 15, tzinfo=IST).timestamp()
            assert is_cache_fresh(cache_file, current_dt=naive_9am) is False

        # Naive pre-8:30 AM IST vs yesterday 10:00 AM IST -> Fresh
        naive_7am = datetime(2026, 11, 23, 7, 0)
        with patch.object(Path, "stat") as mock_stat:
            mock_stat.return_value.st_mtime = datetime(2026, 11, 22, 10, 0, tzinfo=IST).timestamp()
            assert is_cache_fresh(cache_file, current_dt=naive_7am) is True

    @pytest.mark.asyncio
    async def test_ensure_loaded_disk_cache_refresh_and_html_guard(self, tmp_path):
        cache = InstrumentsCache(cache_file=tmp_path / "instruments_disk.csv")

        mock_resp = MagicMock(status_code=200, text=self.SAMPLE_INSTRUMENTS_CSV, headers={"content-type": "text/csv"})
        mock_client = AsyncMock()
        mock_client.get.return_value = mock_resp
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client

        with patch("src.data.instruments_cache.httpx.AsyncClient", return_value=mock_cm):
            await cache.ensure_loaded(force_refresh=True)
        assert len(cache) == 4
        assert cache.get_tick_size("NSE", "SBIN") == 0.10

        # Fresh disk cache in new instance should avoid HTTP call
        cache2 = InstrumentsCache(cache_file=tmp_path / "instruments_disk.csv")
        with (
            patch.object(cache2, "is_fresh", return_value=True),
            patch("src.data.instruments_cache.httpx.AsyncClient") as mock_http_cls,
        ):
            await cache2.ensure_loaded()
        mock_http_cls.assert_not_called()
        assert cache2.get_tick_size("NSE", "PENNY") == 0.01

        # Blank instrument_token should not crash
        csv_blank_token = "instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange\n,1594,INFY,INFOSYS,1870.0,,0.0,0.05,1,EQ,NSE,NSE\n"
        parsed = parse_instruments_csv(csv_blank_token)
        assert parsed[("NSE", "INFY")].instrument_token == 0

        # HTML error response must raise RuntimeError
        html_resp = MagicMock(status_code=200, text="<html><body>Error</body></html>", headers={"content-type": "text/html"})
        mock_client_html = AsyncMock()
        mock_client_html.get.return_value = html_resp
        mock_cm_html = AsyncMock()
        mock_cm_html.__aenter__.return_value = mock_client_html
        with patch("src.data.instruments_cache.httpx.AsyncClient", return_value=mock_cm_html):
            with pytest.raises(RuntimeError, match="HTML/empty"):
                await cache.fetch_and_save()

    def test_parse_instruments_csv_handles_whitespace_numeric_fields(self):
        csv_ws = (
            "instrument_token,exchange_token,tradingsymbol,name,last_price,expiry,strike,tick_size,lot_size,instrument_type,segment,exchange\n"
            "  ,5678,TCS,TCS,   ,   ,  ,   ,   ,EQ,NSE,NSE\n"
            " 779521 ,3045,SBIN,SBI, 810.5 ,,0.0, 0.10 , 2 ,EQ,NSE,NSE\n"
        )
        parsed = parse_instruments_csv(csv_ws)
        assert ("NSE", "TCS") in parsed
        assert parsed[("NSE", "TCS")].instrument_token == 0
        assert parsed[("NSE", "TCS")].last_price == 0.0
        assert parsed[("NSE", "TCS")].tick_size == DEFAULT_TICK_SIZE
        assert parsed[("NSE", "TCS")].lot_size == 1

        assert ("NSE", "SBIN") in parsed
        assert parsed[("NSE", "SBIN")].last_price == 810.5
        assert parsed[("NSE", "SBIN")].tick_size == 0.10
        assert parsed[("NSE", "SBIN")].lot_size == 2


# =====================================================================
# 3. Screener Adapter & Provider Tests
# =====================================================================


class TestScreenerAdapter:
    """Verify quarterly SQLite cache, concurrency=1, and >=2.5s pacing."""

    @pytest.fixture
    def ledger(self, tmp_path):
        db_path = tmp_path / "screener_test.db"
        return SQLiteLedger(db_path=db_path)

    @pytest.mark.asyncio
    async def test_cache_hit_avoids_http_call(self, ledger):
        # Populate ledger cache
        sample_data = {
            "symbol": "RELIANCE",
            "name": "Reliance Industries Ltd",
            "pe_ratio": 24.5,
            "roe": 14.2,
            "debt_to_equity": 0.42,
        }
        ledger.set_screener_cache("RELIANCE", sample_data, ttl_days=60)

        mock_scraper = AsyncMock(spec=ScreenerScraper)
        adapter = ScreenerAdapter(ledger=ledger, scraper=mock_scraper)

        result = await adapter.get_fundamentals("RELIANCE")
        assert result.symbol == "RELIANCE"
        assert result.pe_ratio == 24.5
        assert result.roe == 14.2
        # Mock scraper should NOT have been called
        mock_scraper.get_fundamentals.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_miss_scrapes_and_caches_in_ledger(self, ledger):
        mock_scraper = AsyncMock(spec=ScreenerScraper)
        mock_scraper.get_fundamentals.return_value = FundamentalData(
            symbol="TCS",
            name="Tata Consultancy Services Ltd",
            pe_ratio=28.0,
            roe=32.0,
            market_cap=1500000,
        )

        adapter = ScreenerAdapter(
            ledger=ledger,
            scraper=mock_scraper,
            min_pacing_seconds=0.01,  # fast for tests
        )

        assert ledger.get_screener_cache("TCS") is None

        result = await adapter.get_fundamentals("TCS")
        assert result.symbol == "TCS"
        assert result.pe_ratio == 28.0
        mock_scraper.get_fundamentals.assert_called_once_with("TCS")

        # Verify it is now in SQLite ledger
        cached = ledger.get_screener_cache("TCS")
        assert cached is not None
        assert cached["pe_ratio"] == 28.0

    @pytest.mark.asyncio
    async def test_pacing_and_concurrency_lock(self, ledger):
        mock_scraper = AsyncMock(spec=ScreenerScraper)
        mock_scraper.get_fundamentals.side_effect = lambda s: FundamentalData(symbol=s, pe_ratio=20.0)

        adapter = ScreenerAdapter(
            ledger=ledger,
            scraper=mock_scraper,
            min_pacing_seconds=0.1,  # 100ms pacing for testing
        )

        t0 = asyncio.get_event_loop().time()
        # Fire 2 concurrent requests
        res1, res2 = await asyncio.gather(
            adapter.get_fundamentals("SYM1"),
            adapter.get_fundamentals("SYM2"),
        )
        elapsed = asyncio.get_event_loop().time() - t0

        assert res1.symbol == "SYM1"
        assert res2.symbol == "SYM2"
        # At least 1 pacing interval must have been enforced
        assert elapsed >= 0.09

    @pytest.mark.asyncio
    async def test_backoff_on_429(self, ledger):
        mock_scraper = AsyncMock(spec=ScreenerScraper)
        # First call fails with 429 error message, second succeeds
        mock_scraper.get_fundamentals.side_effect = [
            FundamentalData(symbol="WIPRO", error="HTTP 429 Too Many Requests"),
            FundamentalData(symbol="WIPRO", pe_ratio=18.5),
        ]

        adapter = ScreenerAdapter(
            ledger=ledger,
            scraper=mock_scraper,
            min_pacing_seconds=0.01,
            initial_backoff_seconds=0.05,
            max_retries=2,
        )

        result = await adapter.get_fundamentals("WIPRO")
        assert result.pe_ratio == 18.5
        assert mock_scraper.get_fundamentals.call_count == 2

    @pytest.mark.asyncio
    async def test_screener_scraper_consolidated_url_and_404_fallback(self):
        sample_html = """
        <html><body>
          <h1 class="margin-0">Reliance Industries Ltd</h1>
          <ul id="top-ratios">
            <li class="flex flex-space-between">
              <span class="name">Market Cap</span>
              <span class="nowrap value">₹ <span class="number">19,50,000</span> Cr.</span>
            </li>
            <li class="flex flex-space-between">
              <span class="name">Stock P/E</span>
              <span class="nowrap value"><span class="number">28.4</span></span>
            </li>
            <li class="flex flex-space-between">
              <span class="name">ROE</span>
              <span class="nowrap value"><span class="number">11.2</span> %</span>
            </li>
          </ul>
          <div id="warehouse-data">Sales growth 3Years: + 14.5 % Profit growth 3Years: - 2.5 %</div>
        </body></html>
        """
        scraper = ScreenerScraper(fallback_delay_seconds=0.0)
        resp_ok = MagicMock(status_code=200, text=sample_html)
        resp_ok.raise_for_status = MagicMock()

        with patch.object(scraper._client, "get", new=AsyncMock(return_value=resp_ok)) as m_get:
            data = await scraper.get_fundamentals("RELIANCE")
        m_get.assert_awaited_once_with("https://www.screener.in/company/RELIANCE/consolidated/")
        assert data.market_cap == 1950000.0
        assert data.pe_ratio == 28.4
        assert data.roe == 11.2
        assert data.revenue_growth_3yr == 14.5
        assert data.profit_growth_3yr == -2.5

        # 404 on consolidated falls back to standalone
        resp_404 = MagicMock(status_code=404, text="")
        with patch.object(scraper._client, "get", new=AsyncMock(side_effect=[resp_404, resp_ok])) as m_get2:
            data2 = await scraper.get_fundamentals("STANDALONECO")
        assert m_get2.await_count == 2
        assert m_get2.await_args_list[0].args[0].endswith("/STANDALONECO/consolidated/")
        assert m_get2.await_args_list[1].args[0].endswith("/STANDALONECO/")
        assert data2.pe_ratio == 28.4

        # 429 on consolidated must NOT fall back to standalone
        resp_429 = MagicMock(status_code=429, text="Too Many Requests")
        with patch.object(scraper._client, "get", new=AsyncMock(return_value=resp_429)) as m_get3:
            data3 = await scraper.get_fundamentals("RATELIM")
        m_get3.assert_awaited_once()
        assert data3.error and "429" in data3.error
        await scraper.close()

    def test_screener_scraper_parses_multiline_warehouse_data(self):
        html = """
        <html><body>
          <h1 class="margin-0">Test Co</h1>
          <div id="warehouse-data">
            <div>Sales growth 3Yrs</div>
            <div>+ 12.5 %</div>
            <div>Profit growth 3Yrs</div>
            <div>- 4.25 %</div>
          </div>
        </body></html>
        """
        scraper = ScreenerScraper()
        data = scraper._parse_html(html, "TEST")
        assert data.revenue_growth_3yr == 12.5
        assert data.profit_growth_3yr == -4.25

    @pytest.mark.asyncio
    async def test_screener_adapter_fail_closed_on_broken_html(self, ledger):
        mock_scraper = AsyncMock(spec=ScreenerScraper)
        mock_scraper.get_fundamentals.return_value = FundamentalData(symbol="BROKEN")

        adapter = ScreenerAdapter(ledger=ledger, scraper=mock_scraper, min_pacing_seconds=0.01)
        result = await adapter.get_fundamentals("BROKEN")

        assert result.error == STALE_SCHEMA_ERROR
        assert ledger.get_screener_cache("BROKEN") is None

    @pytest.mark.asyncio
    async def test_screener_adapter_persisted_multi_hour_cooldown(self, ledger):
        # Pre-cache one symbol to confirm cache hits still work during cooldown
        ledger.set_screener_cache("INFY", {"symbol": "INFY", "pe_ratio": 25.0}, ttl_days=60)

        mock_scraper = AsyncMock(spec=ScreenerScraper)
        mock_scraper.get_fundamentals.return_value = FundamentalData(
            symbol="HDFCBANK", error="HTTP 429 rate limit/forbidden from Screener.in"
        )

        adapter1 = ScreenerAdapter(
            ledger=ledger,
            scraper=mock_scraper,
            min_pacing_seconds=0.01,
            initial_backoff_seconds=0.01,
            max_retries=1,
            cooldown_seconds=4 * 3600.0,
        )
        with pytest.raises(ScreenerRateLimitError):
            await adapter1.get_fundamentals("HDFCBANK")

        cooldown_record = ledger.get_screener_cache(COOLDOWN_CACHE_KEY)
        assert cooldown_record is not None
        assert "cooldown_until" in cooldown_record

        # Fresh adapter sharing SQLite ledger must immediately block outbound calls
        mock_scraper2 = AsyncMock(spec=ScreenerScraper)
        adapter2 = ScreenerAdapter(ledger=ledger, scraper=mock_scraper2, min_pacing_seconds=0.01)
        with pytest.raises(ScreenerRateLimitError, match="cooldown active"):
            await adapter2.get_fundamentals("ICICIBANK")
        mock_scraper2.get_fundamentals.assert_not_called()

        # Cached symbol still returns from SQLite during cooldown
        cached_infy = await adapter2.get_fundamentals("INFY")
        assert cached_infy.pe_ratio == 25.0

        # HTTPStatusError(403) directly raised by custom scraper also persists cooldown
        req = httpx.Request("GET", "https://www.screener.in/company/SBIN/consolidated/")
        resp_403 = httpx.Response(403, request=req)
        mock_scraper3 = AsyncMock(spec=ScreenerScraper)
        mock_scraper3.get_fundamentals.side_effect = httpx.HTTPStatusError("403", request=req, response=resp_403)
        ledger2 = SQLiteLedger(db_path=Path(ledger.db_path).parent / "cooldown2.db")
        adapter3 = ScreenerAdapter(
            ledger=ledger2,
            scraper=mock_scraper3,
            min_pacing_seconds=0.01,
            initial_backoff_seconds=0.01,
            max_retries=1,
        )
        with pytest.raises(ScreenerRateLimitError, match="403"):
            await adapter3.get_fundamentals("SBIN")
        assert ledger2.get_screener_cache(COOLDOWN_CACHE_KEY) is not None

    def test_screener_scraper_missing_or_dash_debt_to_equity_is_none(self):
        scraper = ScreenerScraper()
        html_missing = """
        <html><body>
          <h1 class="margin-0">Missing DE Co</h1>
          <ul id="top-ratios">
            <li><span class="name">Stock P/E</span><span class="value">22.5</span></li>
            <li><span class="name">Industry PE</span><span class="value">28.0</span></li>
          </ul>
        </body></html>
        """
        data_missing = scraper._parse_html(html_missing, "MISSING")
        assert data_missing.debt_to_equity is None
        assert data_missing.sector_peer_pe == 28.0

        html_dash = """
        <html><body>
          <h1 class="margin-0">Dash DE Co</h1>
          <ul id="top-ratios">
            <li><span class="name">Debt to equity</span><span class="value">—</span></li>
          </ul>
        </body></html>
        """
        assert scraper._parse_html(html_dash, "DASH").debt_to_equity is None

        html_na = """
        <html><body>
          <h1 class="margin-0">NA DE Co</h1>
          <ul id="top-ratios">
            <li><span class="name">Debt to equity</span><span class="value">N.A.</span></li>
          </ul>
        </body></html>
        """
        assert scraper._parse_html(html_na, "NA").debt_to_equity is None

        html_zero = """
        <html><body>
          <h1 class="margin-0">Zero DE Co</h1>
          <ul id="top-ratios">
            <li><span class="name">Debt to equity</span><span class="value">0.00</span></li>
          </ul>
        </body></html>
        """
        assert scraper._parse_html(html_zero, "ZERO").debt_to_equity == 0.0

    @pytest.mark.asyncio
    async def test_screener_adapter_legacy_cache_without_debt_to_equity_defaults_to_none(self, ledger):
        ledger.set_screener_cache(
            "LEGACY",
            {"symbol": "LEGACY", "name": "Legacy Cached Co", "pe_ratio": 19.5, "roe": 18.0},
            ttl_days=60,
        )
        mock_scraper = AsyncMock(spec=ScreenerScraper)
        adapter = ScreenerAdapter(ledger=ledger, scraper=mock_scraper)
        data = await adapter.get_fundamentals("LEGACY")
        assert data.debt_to_equity is None
        mock_scraper.get_fundamentals.assert_not_called()


# =====================================================================
# 4. Clean-Room Technical Indicator Tests
# =====================================================================


class TestCleanRoomIndicators:
    """Verify RSI pullback-curl, Wilder ATR, GMMA ribbons, and Heikin-Ashi formulas."""

    def test_wilder_rsi_calculation(self):
        # Series with known dip and recovery: 100 -> 80 (oversold) -> 85 (recovery curl)
        prices = [
            100.0, 98.0, 96.0, 94.0, 92.0, 90.0, 88.0, 86.0, 84.0, 82.0,
            80.0, 78.0, 76.0, 74.0, 72.0, 71.0, 73.0, 76.0
        ]
        s = pd.Series(prices)
        rsi = calculate_wilder_rsi(s, period=14)

        assert len(rsi) == len(prices)
        assert np.isnan(rsi.iloc[13])
        assert not np.isnan(rsi.iloc[14])
        # RSI at index 15 was low, index 16 & 17 curled up
        assert rsi.iloc[-1] > rsi.iloc[-2]
        assert 0.0 <= rsi.iloc[-1] <= 100.0

    def test_rsi_pullback_curl_detection(self):
        scanner = TechnicalDipScanner(rsi_min=30.0, rsi_max=42.0)
        # Create RSI series where last 3 values are: 35.0, 36.5, 38.0 (inside zone, curling up)
        rsi_series = pd.Series([55.0, 50.0, 45.0, 38.0, 35.0, 36.5, 38.0])
        is_curl, msg = scanner.check_rsi_pullback_curl(rsi_series)
        assert is_curl is True
        assert "curling up" in msg

        # Still falling: 38.0, 35.0, 33.0 (inside zone, but NOT curling up)
        rsi_falling = pd.Series([55.0, 50.0, 45.0, 38.0, 35.0, 33.0])
        is_curl_f, msg_f = scanner.check_rsi_pullback_curl(rsi_falling)
        assert is_curl_f is False
        assert "still falling" in msg_f

    def test_wilder_atr_calculation(self):
        # 20 bars of synthetic data
        n = 20
        high = pd.Series([105.0 + i for i in range(n)])
        low = pd.Series([95.0 + i for i in range(n)])
        close = pd.Series([100.0 + i for i in range(n)])

        atr = calculate_wilder_atr(high, low, close, period=14)
        assert len(atr) == n
        assert np.isnan(atr.iloc[13])
        assert not np.isnan(atr.iloc[14])
        # In this steady bar setup, high - low is constantly 10.0
        assert pytest.approx(atr.iloc[-1], abs=0.5) == 10.0

    def test_gmma_ribbons(self):
        prices = pd.Series([100.0 * (1.005 ** i) for i in range(70)])  # upward trend
        gmma = calculate_gmma(prices)
        assert "short" in gmma
        assert "long" in gmma
        assert "EMA_3" in gmma["short"].columns
        assert "EMA_15" in gmma["short"].columns
        assert "EMA_30" in gmma["long"].columns
        assert "EMA_60" in gmma["long"].columns

        # In a steady uptrend, EMA_30 > EMA_60
        assert gmma["long"]["EMA_30"].iloc[-1] > gmma["long"]["EMA_60"].iloc[-1]

    def test_heikin_ashi_conversion(self):
        open_p = pd.Series([100.0, 102.0, 104.0])
        high_p = pd.Series([103.0, 106.0, 108.0])
        low_p = pd.Series([99.0, 101.0, 103.0])
        close_p = pd.Series([102.0, 105.0, 107.0])

        ha = calculate_heikin_ashi(open_p, high_p, low_p, close_p)
        assert "HA_Open" in ha.columns
        assert "HA_Close" in ha.columns
        # HA Close is average of (O + H + L + C)
        expected_close_0 = (100.0 + 103.0 + 99.0 + 102.0) / 4.0
        assert ha["HA_Close"].iloc[0] == expected_close_0
        # Second bar HA Open is average of prior bar HA Open and HA Close
        expected_open_1 = (ha["HA_Open"].iloc[0] + ha["HA_Close"].iloc[0]) / 2.0
        assert ha["HA_Open"].iloc[1] == expected_open_1

    def test_dip_scanner_full_evaluation(self):
        # Create a 60-bar synthetic dataframe simulating a quality dip recovery
        np.random.seed(42)
        n = 60
        # Base steady uptrend to establish 200/50 DMA and GMMA
        base = np.linspace(100.0, 140.0, n)
        # Introduce a controlled pullback into bars 50-57, then curling up on bars 58-59
        base[50:57] = [135, 132, 128, 124, 121, 120, 120.5]
        base[57:] = [121.5, 123.0, 125.0]

        df = pd.DataFrame({
            "OPEN": base - 0.5,
            "HIGH": base + 2.0,
            "LOW": base - 1.5,
            "CLOSE": base,
            "VOLUME": [500000] * n,
            "DELIV_PER": [55.0] * n,
        })

        scanner = TechnicalDipScanner()
        res = scanner.evaluate(df, symbol="TATAMOTORS")

        assert res.symbol == "TATAMOTORS"
        assert res.last_price == 125.0
        assert res.suggested_stop_loss < res.suggested_entry
        assert res.suggested_target > res.suggested_entry
        assert res.risk_reward_ratio >= 2.0

    def test_weekly_rsi_14_computed_from_dates_and_5bar_fallback(self):
        # >= 80 daily bars -> >= 16 weekly bars -> weekly_rsi_14 populated
        n = 90
        dates = pd.bdate_range("2026-01-01", periods=n)
        close = np.linspace(100.0, 130.0, n)
        close[-5:] = [125.0, 122.0, 120.0, 121.0, 123.0]
        df_dated = pd.DataFrame({
            "DATE": dates,
            "OPEN": close - 0.5,
            "HIGH": close + 1.5,
            "LOW": close - 1.5,
            "CLOSE": close,
            "VOLUME": [100000] * n,
        })
        scanner = TechnicalDipScanner()
        res_dated = scanner.evaluate(df_dated, symbol="INFY")
        assert res_dated.weekly_rsi_14 is not None
        assert 0.0 <= res_dated.weekly_rsi_14 <= 100.0

        # Integer index fallback (no DATE column)
        df_int = df_dated.drop(columns=["DATE"]).copy()
        res_int = scanner.evaluate(df_int, symbol="INFY")
        assert res_int.weekly_rsi_14 is not None
        assert 0.0 <= res_int.weekly_rsi_14 <= 100.0

        # Short fixture (< 75 bars) yields weekly_rsi_14 is None
        res_short = scanner.evaluate(df_dated.iloc[:60], symbol="INFY")
        assert res_short.weekly_rsi_14 is None

    def test_gmma_trend_rejects_downward_sloping_ema60(self):
        scanner = TechnicalDipScanner()
        # EMA_30 > EMA_60 transiently while EMA_60 is sloping down
        ema30 = pd.Series([110.0, 109.0, 108.0, 107.0, 106.0])
        ema60 = pd.Series([108.0, 107.0, 106.0, 105.0, 104.0])
        ok, msg = scanner.check_gmma_trend({"long": pd.DataFrame({"EMA_30": ema30, "EMA_60": ema60})})
        assert ok is False
        assert "downward" in msg

    def test_gate3_rejects_low_delivery_and_excessive_drawdown_and_nans(self):
        # Deterministic Gate-3 passing setup (>= 60 bars)
        n = 65
        base = np.linspace(100.0, 145.0, n)
        # Controlled pullback from 145 -> ~123 -> 127.5 (-11.15%) curling up at end
        base[53:] = [142.0, 138.0, 134.0, 130.0, 127.0, 125.0, 124.0, 123.5, 123.0, 124.0, 125.5, 127.5]
        df_ok = pd.DataFrame({
            "OPEN": base - 0.5,
            "HIGH": base + 1.5,
            "LOW": base - 1.5,
            "CLOSE": base,
            "VOLUME": [500000] * n,
            "DELIV_PER": [50.0] * (n - 1) + [62.0],
        })
        scanner = TechnicalDipScanner()
        res_ok = scanner.evaluate(df_ok, symbol="VALIDCO")
        assert res_ok.delivery_above_avg is True
        assert res_ok.near_support is True
        assert res_ok.gmma_trend_bullish is True
        assert res_ok.rsi_pullback_curl is True
        assert -15.0 <= res_ok.drawdown_52w_pct <= -5.0
        assert res_ok.is_valid_dip is True

        # Low delivery (42% vs 60% avg — previously bypassed by >=40% rule) must fail Gate 3
        df_low_deliv = df_ok.copy()
        df_low_deliv["DELIV_PER"] = [60.0] * (n - 1) + [42.0]
        res_low_deliv = scanner.evaluate(df_low_deliv, symbol="LOWDELIV")
        assert res_low_deliv.delivery_above_avg is False
        assert res_low_deliv.is_valid_dip is False

        # Excessive drawdown (-22%) outside default (-15.0, -5.0) must fail Gate 3
        df_deep_dd = df_ok.copy()
        df_deep_dd.loc[45, "HIGH"] = 170.0
        res_deep_dd = scanner.evaluate(df_deep_dd, symbol="DEEPDD")
        assert res_deep_dd.drawdown_52w_pct < -15.0
        assert res_deep_dd.is_valid_dip is False

        # Trailing NaN in DELIV_PER and interior NaN in CLOSE handled cleanly without NaN leakage
        df_nan = df_ok.copy()
        df_nan.loc[n - 1, "DELIV_PER"] = np.nan
        df_nan.loc[20, "CLOSE"] = np.nan
        res_nan = scanner.evaluate(df_nan, symbol="NANCO")
        assert res_nan.delivery_above_avg is False
        assert not np.isnan(res_nan.rsi_14)
        assert not np.isnan(res_nan.dma_200)

    def test_evaluate_rejects_ffill_padded_nan_series(self):
        scanner = TechnicalDipScanner()

        # 1 real OHLC row + 39 NaN rows -> must reject as < 30 real bars
        df_one_real = pd.DataFrame(
            {
                "OPEN": [100.0] + [np.nan] * 39,
                "HIGH": [102.0] + [np.nan] * 39,
                "LOW": [98.0] + [np.nan] * 39,
                "CLOSE": [101.0] + [np.nan] * 39,
            }
        )
        res_one = scanner.evaluate(df_one_real, symbol="ONEREAL")
        assert res_one.is_valid_dip is False
        assert "Insufficient historical bars" in res_one.reasons[0]

        # 35 real CLOSE/OPEN/LOW + only 10 real HIGH + 25 NaN HIGH -> real_bars == 10 < 30
        df_sparse_high = pd.DataFrame(
            {
                "OPEN": [100.0] * 35,
                "HIGH": [102.0] * 10 + [np.nan] * 25,
                "LOW": [98.0] * 35,
                "CLOSE": [101.0] * 35,
            }
        )
        res_sparse = scanner.evaluate(df_sparse_high, symbol="SPARSEH")
        assert res_sparse.is_valid_dip is False
        assert "Insufficient historical bars" in res_sparse.reasons[0]

        # 35 real bars + 55 trailing NaNs -> trailing NaNs must NOT fabricate weekly RSI or 200-DMA
        dates = pd.bdate_range("2026-01-01", periods=90)
        closes = list(np.linspace(100.0, 120.0, 35)) + [np.nan] * 55
        df_trailing_nan = pd.DataFrame(
            {
                "DATE": dates,
                "OPEN": closes,
                "HIGH": [c + 1.0 if not np.isnan(c) else np.nan for c in closes],
                "LOW": [c - 1.0 if not np.isnan(c) else np.nan for c in closes],
                "CLOSE": closes,
            }
        )
        res_trail = scanner.evaluate(df_trailing_nan, symbol="TRAILNAN")
        assert res_trail.weekly_rsi_14 is None
        assert res_trail.dma_200 == 0.0

    def test_trailing_nans_trimmed_without_corrupting_dip_or_dmas(self):
        """Trailing NaNs must be trimmed cleanly so they never flip a valid dip or zero 50/200-DMA."""
        scanner = TechnicalDipScanner()

        # Build a 208-bar valid dip (steady uptrend then pullback + bounce)
        n = 208
        base = np.linspace(100.0, 200.0, n)
        base[202:] = [195.0, 189.0, 185.0, 183.0, 184.5, 187.0]
        df_valid = pd.DataFrame(
            {
                "OPEN": base - 0.5,
                "HIGH": base + 1.5,
                "LOW": base - 1.5,
                "CLOSE": base,
                "VOLUME": [500000] * n,
                "DELIV_PER": [50.0] * (n - 1) + [62.0],
            }
        )
        res_clean = scanner.evaluate(df_valid, symbol="TRIMCO")
        assert res_clean.is_valid_dip is True
        assert res_clean.rsi_pullback_curl is True

        # Append 1 trailing NaN row -> must match the clean 208-bar result
        nan_row = pd.DataFrame(
            {
                "OPEN": [np.nan],
                "HIGH": [np.nan],
                "LOW": [np.nan],
                "CLOSE": [np.nan],
                "VOLUME": [np.nan],
                "DELIV_PER": [np.nan],
            }
        )
        df_plus_1 = pd.concat([df_valid, nan_row], ignore_index=True)
        res_plus_1 = scanner.evaluate(df_plus_1, symbol="TRIMCO")
        assert res_plus_1.is_valid_dip is True
        assert res_plus_1.rsi_pullback_curl is True
        assert res_plus_1.rsi_14 == res_clean.rsi_14
        assert res_plus_1.dma_50 == res_clean.dma_50
        assert res_plus_1.dma_200 == res_clean.dma_200

        # 220 real + 50 trailing NaNs -> dma_50 and dma_200 match 220 real bars (not 0.0)
        base_220 = np.linspace(100.0, 180.0, 220)
        df_220 = pd.DataFrame(
            {
                "OPEN": base_220 - 0.5,
                "HIGH": base_220 + 1.0,
                "LOW": base_220 - 1.0,
                "CLOSE": base_220,
            }
        )
        res_220 = scanner.evaluate(df_220, symbol="DMA220")
        nan_50 = pd.DataFrame(
            {
                "OPEN": [np.nan] * 50,
                "HIGH": [np.nan] * 50,
                "LOW": [np.nan] * 50,
                "CLOSE": [np.nan] * 50,
            }
        )
        res_220_trail = scanner.evaluate(pd.concat([df_220, nan_50], ignore_index=True), symbol="DMA220")
        assert res_220_trail.dma_50 == res_220.dma_50
        assert res_220_trail.dma_200 == res_220.dma_200
        assert res_220_trail.dma_50 > 0.0

        # 35 real + 180 trailing NaNs -> trimmed to 35 real bars (no fake 215-bar GMMA/HA)
        base_35 = np.linspace(100.0, 120.0, 35)
        df_35 = pd.DataFrame(
            {
                "OPEN": base_35 - 0.5,
                "HIGH": base_35 + 1.0,
                "LOW": base_35 - 1.0,
                "CLOSE": base_35,
            }
        )
        nan_180 = pd.DataFrame(
            {
                "OPEN": [np.nan] * 180,
                "HIGH": [np.nan] * 180,
                "LOW": [np.nan] * 180,
                "CLOSE": [np.nan] * 180,
            }
        )
        res_35 = scanner.evaluate(df_35, symbol="SHORT35")
        res_35_trail = scanner.evaluate(pd.concat([df_35, nan_180], ignore_index=True), symbol="SHORT35")
        assert res_35_trail.dma_50 == res_35.dma_50
        assert res_35_trail.dma_200 == 0.0
        assert res_35_trail.gmma_trend_bullish == res_35.gmma_trend_bullish
        assert res_35_trail.ha_bullish == res_35.ha_bullish

    def test_long_interior_nan_gap_does_not_decay_rsi_to_100_or_pass_dip(self):
        """34 real + 180 interior NaNs + 1 bounce bar must NOT decay Wilder RSI to 100.0 or pass."""
        pre = [
            *np.linspace(120.0, 135.0, 22).tolist(),
            133.0, 131.0, 129.0, 127.0, 125.0, 123.5, 122.0, 121.0, 120.0, 119.5, 119.0, 118.5,
        ]
        closes = pre + [np.nan] * 180 + [121.0]
        rsi_series = calculate_wilder_rsi(pd.Series(closes), period=14)
        assert float(rsi_series.dropna().iloc[-1]) < 90.0

        df_gap = pd.DataFrame(
            {
                "OPEN": [c - 0.5 if not np.isnan(c) else np.nan for c in closes],
                "HIGH": [c + 1.5 if not np.isnan(c) else np.nan for c in closes],
                "LOW": [c - 1.5 if not np.isnan(c) else np.nan for c in closes],
                "CLOSE": closes,
            }
        )
        scanner = TechnicalDipScanner(require_near_support=False)
        res = scanner.evaluate(df_gap, symbol="GAPCO")
        assert res.rsi_14 < 90.0
        assert res.rsi_pullback_curl is False
        assert res.is_valid_dip is False
        assert any("Data gap reject" in r for r in res.reasons)

    def test_evaluate_200dma_reasons_wording_within_3pct_band(self):
        scanner = TechnicalDipScanner()
        n = 65
        base = np.full(n, 100.0)
        # End at 98.0 -> within 3% below 200-DMA (~99.97)
        base[-1] = 98.0
        df_band = pd.DataFrame(
            {
                "OPEN": base - 0.5,
                "HIGH": base + 1.0,
                "LOW": base - 1.0,
                "CLOSE": base,
            }
        )
        res_band = scanner.evaluate(df_band, symbol="BANDCO")
        assert res_band.above_200_dma is True
        joined_band = " ".join(res_band.reasons)
        assert ">200-DMA" not in joined_band
        assert "within 3%" in joined_band

        # End at >= dma_200 -> explicit >=200-DMA wording
        base_above = np.full(n, 100.0)
        base_above[-1] = 101.0
        df_above = pd.DataFrame(
            {
                "OPEN": base_above - 0.5,
                "HIGH": base_above + 1.0,
                "LOW": base_above - 1.0,
                "CLOSE": base_above,
            }
        )
        res_above = scanner.evaluate(df_above, symbol="ABOVECO")
        assert res_above.above_200_dma is True
        assert ">=200-DMA" in " ".join(res_above.reasons)


# =====================================================================
# 5. TechnicalDipAgent LangGraph Workflow Tests
# =====================================================================


class TestTechnicalDipAgentWorkflow:
    """Verify LangGraph node and workflow execution."""

    @pytest.mark.asyncio
    async def test_evaluate_technical_dip_node(self):
        n = 50
        base = np.linspace(200.0, 250.0, n)
        df = pd.DataFrame({
            "OPEN": base,
            "HIGH": base + 1.0,
            "LOW": base - 1.0,
            "CLOSE": base,
            "VOLUME": [100000] * n,
        })

        state: TechnicalDipState = {
            "query": "Scan INFY for dip setup",
            "symbol": "INFY",
            "historical_bars": df,
            "dip_scan_result": None,
            "is_valid_dip": False,
            "proposed_entry": 0.0,
            "proposed_stop_loss": 0.0,
            "proposed_target": 0.0,
            "risk_reward_ratio": 0.0,
            "reasons": [],
            "error": None,
            "steps_completed": [],
        }

        output = await evaluate_technical_dip_node(state, config={})
        assert output["dip_scan_result"] is not None
        assert output["proposed_entry"] == 250.0
        assert output["proposed_stop_loss"] > 0.0
        assert "evaluate_technical_dip" in output["steps_completed"]

    @pytest.mark.asyncio
    async def test_full_langgraph_pipeline(self):
        graph = create_technical_dip_graph()

        n = 45
        base = np.linspace(500.0, 550.0, n)
        df = pd.DataFrame({
            "OPEN": base,
            "HIGH": base + 2.0,
            "LOW": base - 2.0,
            "CLOSE": base,
            "VOLUME": [200000] * n,
        })

        initial_state: TechnicalDipState = {
            "query": "Is RELIANCE currently dipping?",
            "symbol": "",  # extracted by node
            "historical_bars": df,
            "dip_scan_result": None,
            "is_valid_dip": False,
            "proposed_entry": 0.0,
            "proposed_stop_loss": 0.0,
            "proposed_target": 0.0,
            "risk_reward_ratio": 0.0,
            "reasons": [],
            "error": None,
            "steps_completed": [],
        }

        final_state = await graph.ainvoke(initial_state)
        assert final_state["symbol"] == "RELIANCE"
        assert final_state["dip_scan_result"] is not None
        assert "extract_symbol" in final_state["steps_completed"]
        assert "evaluate_technical_dip" in final_state["steps_completed"]

    @pytest.mark.asyncio
    async def test_missing_historical_bars_returns_error_and_reasons(self):
        state: TechnicalDipState = {
            "query": "Scan INFY",
            "symbol": "INFY",
            "historical_bars": None,
            "dip_scan_result": None,
            "is_valid_dip": False,
            "proposed_entry": 0.0,
            "proposed_stop_loss": 0.0,
            "proposed_target": 0.0,
            "risk_reward_ratio": 0.0,
            "reasons": [],
            "error": None,
            "steps_completed": [],
        }
        output = await evaluate_technical_dip_node(state, config={})
        assert output["is_valid_dip"] is False
        assert output["error"]
        assert output["reasons"] == [output["error"]]

    @pytest.mark.asyncio
    async def test_configurable_historical_bars_provider(self):
        n = 50
        base = np.linspace(200.0, 250.0, n)
        df = pd.DataFrame({
            "OPEN": base,
            "HIGH": base + 1.0,
            "LOW": base - 1.0,
            "CLOSE": base,
            "VOLUME": [100000] * n,
        })
        state: TechnicalDipState = {
            "query": "Scan INFY",
            "symbol": "INFY",
            "historical_bars": None,
            "dip_scan_result": None,
            "is_valid_dip": False,
            "proposed_entry": 0.0,
            "proposed_stop_loss": 0.0,
            "proposed_target": 0.0,
            "risk_reward_ratio": 0.0,
            "reasons": [],
            "error": None,
            "steps_completed": [],
        }
        output = await evaluate_technical_dip_node(
            state,
            config={"configurable": {"historical_bars_provider": lambda sym: df}},
        )
        assert output["dip_scan_result"] is not None
        assert output["proposed_entry"] == 250.0

    @pytest.mark.asyncio
    async def test_evaluate_technical_dip_node_uses_get_settings_cli_overrides(self):
        n = 65
        base = np.linspace(100.0, 145.0, n)
        # Controlled dip with ~ -25% drawdown from a spike at bar 40 (outside default [-15, -5])
        base[53:] = [142.0, 138.0, 134.0, 130.0, 127.0, 125.0, 124.0, 123.5, 123.0, 124.0, 125.5, 127.5]
        highs = base + 1.5
        highs[40] = 170.0  # drawdown = (127.5 - 170) / 170 = -25%
        df = pd.DataFrame(
            {
                "OPEN": base - 0.5,
                "HIGH": highs,
                "LOW": base - 1.5,
                "CLOSE": base,
                "VOLUME": [500000] * n,
                "DELIV_PER": [50.0] * (n - 1) + [62.0],
            }
        )
        state: TechnicalDipState = {
            "query": "Scan INFY",
            "symbol": "INFY",
            "historical_bars": df,
            "dip_scan_result": None,
            "is_valid_dip": False,
            "proposed_entry": 0.0,
            "proposed_stop_loss": 0.0,
            "proposed_target": 0.0,
            "risk_reward_ratio": 0.0,
            "reasons": [],
            "error": None,
            "steps_completed": [],
        }

        try:
            reset_settings()
            default_out = await evaluate_technical_dip_node(state, config={})
            assert default_out["is_valid_dip"] is False

            get_settings(
                force_reload=True,
                dip_scanner_drawdown_min=-40.0,
                dip_scanner_drawdown_max=-1.0,
                dip_scanner_require_near_support=False,
            )
            override_out = await evaluate_technical_dip_node(state, config={})
            assert override_out["is_valid_dip"] is True
        finally:
            reset_settings()


# =====================================================================
# 6. BSE Scraper, Adapter & StockEventsAgent Tests
# =====================================================================


class TestBSEScraperAndAdapter:
    """Verify async BSE scrip loading, dividend extraction, and days_back filtering."""

    @pytest.mark.asyncio
    async def test_bse_scrip_code_async_fetch_and_cache(self, tmp_path):
        cache_path = tmp_path / "bse_scrip_codes.json"
        bse_csv = "FinInstrmId,TckrSymb\n500325,RELIANCE\n532540,TCS\n"
        resp_html = MagicMock(status_code=200, text="<!doctype html><html>WAF</html>")
        resp_csv = MagicMock(status_code=200, text=bse_csv)

        mock_client = AsyncMock()
        mock_client.get.side_effect = [resp_html, resp_csv]
        mock_cm = AsyncMock()
        mock_cm.__aenter__.return_value = mock_client

        scraper = BSEScraper(scrip_cache_path=cache_path)
        events_json = {
            "Table": [
                {
                    "NEWSSUB": "Board Meeting",
                    "HEADLINE": "Board recommends Final Dividend of Rs. 45.00/- per equity share of face value Rs. 10/- each",
                    "ATTACHMENTNAME": "ann.pdf",
                    "NEWS_DT": datetime.now().strftime("%Y-%m-%dT10:00:00"),
                }
            ]
        }
        resp_ann = MagicMock(status_code=200)
        resp_ann.raise_for_status = MagicMock()
        resp_ann.json.return_value = events_json

        with (
            patch("src.data.scrapers.bse.httpx.AsyncClient", return_value=mock_cm),
            patch.object(scraper._client, "get", new=AsyncMock(return_value=resp_ann)) as m_ann,
        ):
            events = await scraper.get_corporate_events("RELIANCE")

        assert cache_path.exists()
        assert m_ann.await_args.kwargs["params"]["strScrip"] == "500325"
        assert len(events) == 1
        assert events[0].category == "dividend"
        assert events[0].dividend_amount == 45.0
        await scraper.close()

    def test_bse_dividend_amount_extraction_ignores_face_value(self):
        assert extract_dividend_amount(
            "Board recommends Final Dividend of Rs. 45.00/- per equity share of face value Rs. 10/- each"
        ) == 45.0
        assert extract_dividend_amount(
            "Final Dividend of Rs. 45/- per equity share of face value Rs. 10/- each"
        ) == 45.0
        assert extract_dividend_amount(
            "Interim Dividend @ 50% on equity shares of face value Rs. 10/- each"
        ) is None
        assert extract_dividend_amount(
            "Interim Dividend (Face Value: Rs. 10/-) of ₹12.50"
        ) == 12.5
        assert extract_dividend_amount(
            "Interim Dividend - Face Value - Rs. 10/- - Rs. 25/- per share"
        ) == 25.0
        assert extract_dividend_amount(
            "Interim Dividend (F.V.: Re. 1/-) of Rs. 5/-"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend of Rs. 5/- (Face Value: Rs. 10/-)"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend of Rs. 5/- (Face Value Rs. 10/-)"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend (FV = Re. 1/-) of Rs. 5/-"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend of Rs. 5/- (FV=Rs. 10/-)"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend (Re. 1/- F.V.) of Rs. 5/-"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend (Rs. 10/- (F.V.)) of Rs. 5/-"
        ) == 5.0
        assert extract_dividend_amount(
            "Interim Dividend (Rs. 10/- each F.V.) of Rs. 5/-"
        ) == 5.0
        assert extract_dividend_amount("Dividend of Rs. 10/- F.V.") is None
        assert extract_dividend_amount(
            "Interim Dividend of Rs. 1,250 crore on F.V. Rs. 10/-"
        ) is None
        assert extract_dividend_amount("Special Dividend ₹12.50") == 12.5
        assert extract_dividend_amount("Board Meeting for Q2 Results") is None
        # Aggregate crore payout must never mask the explicit per-share amount.
        assert extract_dividend_amount(
            "Final Dividend of Rs. 500 crore total payout (Rs. 15 per share)"
        ) == 15.0
        assert extract_dividend_amount("F.V.: Re. 1/- interim dividend Rs. 5/-") == 5.0
        assert extract_dividend_amount("Dividend on equity shares of Rs. 10/- face-value") is None
        assert extract_dividend_amount("Interim Dividend on equity shares of Rs. 10/- each (Face Value)") is None
        assert extract_dividend_amount("Dividend of Rs. 10/- each (F.V.)") is None
        assert extract_dividend_amount("Dividend on shares of face value 10 per share") is None
        assert extract_dividend_amount("Dividend on shares of F.V. 10/-") is None
        assert (
            extract_dividend_amount(
                "Interim Dividend of Rs. 5/- on equity shares of Rs. 10/- each (Face Value)"
            )
            == 5.0
        )
        assert (
            extract_dividend_amount(
                "Interim Dividend of Rs. 5/- on equity shares of face-value 10 per share"
            )
            == 5.0
        )
        assert (
            extract_dividend_amount(
                "Interim Dividend of Rs. 7.50 on paid-up value Rs. 10/- each"
            )
            == 7.5
        )

    @pytest.mark.parametrize(
        "text, expected",
        [
            # Suffix face-value followed by dividend must NOT swallow dividend or leak 10.0
            ("Dividend on equity shares of Rs. 10/- face value: Rs. 5/- per share", 5.0),
            ("Interim Dividend on shares of Rs. 10/- face value Rs. 5/- per share", 5.0),
            ("Dividend on shares of Rs. 10/- face value is Rs. 5/- per share", 5.0),
            ("Dividend on equity shares of Rs. 10/- F.V. - Rs. 5/- per share", 5.0),
            ("Interim Dividend on equity shares of Rs. 10/- each F.V. Rs. 5/-", 5.0),
            ("Interim Dividend on shares of Rs. 10/- each Face Value @ Rs. 5/- per share", 5.0),
            ("Dividend on equity shares of Rs. 10/- face-value 5 per share", 5.0),
            # Parenthesized prefix face-value preceded by share denomination
            ("Dividend on equity shares of Rs. 10/- (Face Value of Rs. 10/-)", None),
            ("Dividend on equity shares of Rs. 10/- each (F.V. Rs. 10/-)", None),
            ("Interim Dividend of Rs. 5/- on equity shares of Rs. 10/- (Face Value of Rs. 10/-)", 5.0),
            ("Interim Dividend of Rs. 5/- on equity shares of Rs. 10/- each (F.V. Rs. 10/-)", 5.0),
            # Equal dividend and face value must still preserve the dividend
            ("Interim Dividend of Rs. 5/- (Face Value: Rs. 5/-)", 5.0),
            ("Interim Dividend of Rs. 5/- per share (Face Value: Rs. 5/-)", 5.0),
            # "per share" face-value variants & compound connectors
            ("Dividend on equity shares of face value per share of Rs. 10/-", None),
            ("Dividend on equity shares of Rs. 10/- per share (Face Value)", None),
            ("Dividend on equity shares of Rs. 10/- per equity share (F.V.)", None),
            ("Dividend on equity shares of 10 per share (Face Value)", None),
            ("Dividend on equity shares of Rs. 10/- each with F.V.", None),
            ("Interim Dividend of Rs. 5/- on equity shares of Rs. 10/- each with F.V.", 5.0),
            # Dividend "per share of face value" must NOT be stripped by suffix FV
            ("Interim Dividend of Rs. 5/- per share of face value Rs. 10/-", 5.0),
            ("Interim Dividend of Rs. 5/- of face value Rs. 10/-", 5.0),
            ("Dividend on equity shares of Rs. 10/- of F.V.", None),
        ],
    )
    def test_bse_dividend_suffix_fv_ordering_and_per_share_edge_cases(
        self, text: str, expected: float | None
    ):
        assert extract_dividend_amount(text) == expected

    @pytest.mark.asyncio
    async def test_bse_scraper_handles_null_table(self, tmp_path):
        cache_path = tmp_path / "bse_scrip_codes.json"
        cache_path.write_text('{"INFY": "500209"}', encoding="utf-8")
        scraper = BSEScraper(scrip_cache_path=cache_path)
        resp_null = MagicMock(status_code=200)
        resp_null.raise_for_status = MagicMock()
        resp_null.json.return_value = {"Table": None}

        with patch.object(scraper._client, "get", new=AsyncMock(return_value=resp_null)):
            events = await scraper.get_corporate_events("INFY")
        assert events == []
        await scraper.close()

    @pytest.mark.asyncio
    async def test_bse_adapter_filters_by_days_back_and_keeps_future_events(self):
        ref = date(2026, 11, 24)
        mock_scraper = AsyncMock(spec=BSEScraper)
        mock_scraper.get_corporate_events.return_value = [
            CorporateEvent("Old AGM", "other", "", "", datetime(2026, 10, 1, 10, 0), "INFY"),
            CorporateEvent("Recent Results", "earnings", "", "", datetime(2026, 11, 19, 10, 0), "INFY"),
            CorporateEvent("Upcoming Dividend", "dividend", "Rs. 20 per share", "", datetime(2026, 11, 27, 10, 0), "INFY", dividend_amount=20.0),
        ]

        adapter = BSEEventsAdapter(scraper=mock_scraper)
        assert isinstance(adapter, CorporateEventsProvider)

        events = await adapter.get_corporate_events("INFY", days_back=30, reference_date=ref)
        mock_scraper.get_corporate_events.assert_awaited_once_with("INFY", limit=30)
        titles = [e["title"] for e in events]
        assert "Old AGM" not in titles
        assert "Recent Results" in titles
        assert "Upcoming Dividend" in titles


class TestStockEventsAgentWorkflow:
    """Verify StockEventsAgent adapter closing and CorporateEventsProvider compatibility."""

    @pytest.mark.asyncio
    async def test_stock_events_agent_closes_owned_adapter_no_nameerror(self):
        mock_adapter = AsyncMock()
        mock_adapter.get_corporate_events.return_value = [
            {
                "title": "Interim Dividend Rs. 15",
                "category": "dividend",
                "description": "Interim Dividend Rs. 15 per share",
                "date": "2026-11-24",
                "url": "https://bseindia.com/x.pdf",
                "symbol": "INFY",
                "dividend_amount": 15.0,
            }
        ]
        mock_adapter.close = AsyncMock()

        with patch("src.agents.workflows.stock_events.BSEEventsAdapter", return_value=mock_adapter):
            agent = StockEventsAgent()
            events = await agent.get_events("events for INFY", symbol="INFY")

        assert len(events) == 1
        assert events[0]["dividend_amount"] == 15.0
        mock_adapter.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_stock_events_agent_accepts_base_protocol_provider(self):
        class MinimalEventsProvider:
            async def get_corporate_events(self, symbol: str):
                return [
                    {
                        "title": "Q2 Results",
                        "category": None,
                        "date": "2026-11-20",
                        "url": "",
                        "symbol": symbol,
                    }
                ]

        provider = MinimalEventsProvider()
        assert isinstance(provider, CorporateEventsProvider)
        agent = StockEventsAgent(events_provider=provider)
        events = await agent.get_events("events for TCS", symbol="TCS")
        assert len(events) == 1
        formatted = await agent.get_events_formatted("events for TCS", symbol="TCS")
        assert "Q2 Results" in formatted
