"""Tests for fundamental analysis agent."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.agents.tools.symbol_tools import extract_symbol
from src.agents.workflows.fundamental_analysis import (
    FundamentalScore,
    analyze_fundamentals,
    close_screener_adapter,
    evaluate_gate1_fundamentals,
    fetch_fundamentals_node,
    format_fundamentals_for_llm,
    get_screener_adapter,
)
from src.config.settings import get_settings
from src.data.providers.base import FundamentalDataProvider
from src.data.providers.screener_adapter import (
    STALE_SCHEMA_ERROR,
    ScreenerRateLimitError,
)
from src.data.scrapers.screener import FundamentalData


@pytest.fixture(autouse=True)
def _offline_symbol_tools(monkeypatch, tmp_path):
    """Ensure symbol_tools never hits NSE HTTP or writes repo data/ during tests."""
    import src.agents.tools.symbol_tools as st

    monkeypatch.setattr(st, "_fetch_nse_equity_list", dict)
    monkeypatch.setattr(st, "_CACHE_FILE", tmp_path / "nse_symbols.json")
    monkeypatch.setattr(st, "_nse_loaded", False)
    st._nse_symbols.clear()
    st._nse_name_to_symbol.clear()


class TestFundamentalScore:
    """Test FundamentalScore dataclass."""

    def test_total_score_calculation(self):
        """Test that total_score correctly sums all category scores."""
        score = FundamentalScore(
            valuation_score=2,
            profitability_score=1,
            growth_score=0,
            financial_health_score=-1,
            promoter_score=1,
        )
        assert score.total_score == 3  # 2+1+0-1+1 = 3

    def test_total_score_max(self):
        """Test maximum possible score."""
        score = FundamentalScore(
            valuation_score=2,
            profitability_score=2,
            growth_score=2,
            financial_health_score=2,
            promoter_score=2,
        )
        assert score.total_score == 10

    def test_total_score_min(self):
        """Test minimum possible score."""
        score = FundamentalScore(
            valuation_score=-2,
            profitability_score=-2,
            growth_score=-2,
            financial_health_score=-2,
            promoter_score=-2,
        )
        assert score.total_score == -10

    def test_recommendation_strong_buy(self):
        """Test STRONG BUY recommendation for high scores."""
        score = FundamentalScore(
            valuation_score=2,
            profitability_score=2,
            growth_score=1,
            financial_health_score=1,
            promoter_score=0,
        )
        assert score.total_score == 6
        assert score.recommendation == "STRONG BUY"

    def test_recommendation_buy(self):
        """Test BUY recommendation for medium-high scores."""
        score = FundamentalScore(
            valuation_score=1,
            profitability_score=1,
            growth_score=0,
            financial_health_score=0,
            promoter_score=1,
        )
        assert score.total_score == 3
        assert score.recommendation == "BUY"

    def test_recommendation_hold(self):
        """Test HOLD recommendation for neutral scores."""
        score = FundamentalScore(
            valuation_score=0,
            profitability_score=0,
            growth_score=0,
            financial_health_score=0,
            promoter_score=0,
        )
        assert score.total_score == 0
        assert score.recommendation == "HOLD"

    def test_recommendation_sell(self):
        """Test SELL recommendation for negative scores."""
        score = FundamentalScore(
            valuation_score=-1,
            profitability_score=-1,
            growth_score=-1,
            financial_health_score=0,
            promoter_score=0,
        )
        assert score.total_score == -3
        assert score.recommendation == "SELL"

    def test_recommendation_strong_sell(self):
        """Test STRONG SELL recommendation for very negative scores."""
        score = FundamentalScore(
            valuation_score=-2,
            profitability_score=-2,
            growth_score=-1,
            financial_health_score=-1,
            promoter_score=0,
        )
        assert score.total_score == -6
        assert score.recommendation == "STRONG SELL"


class TestAnalyzeFundamentals:
    """Test the analyze_fundamentals scoring function."""

    def test_excellent_stock(self):
        """Test scoring for a stock with excellent fundamentals."""
        data = FundamentalData(
            symbol="TCS",
            name="Tata Consultancy Services",
            pe_ratio=25,  # Good P/E
            pb_ratio=10,  # Average P/B
            dividend_yield=1.5,  # Decent yield
            roe=40,  # Excellent ROE
            roce=45,  # Excellent ROCE
            revenue_growth_3yr=12,  # Good growth
            profit_growth_3yr=15,  # Good growth
            debt_to_equity=0.1,  # Very low debt
            current_ratio=2.5,  # Strong current ratio
            promoter_holding=72,  # High promoter holding
            promoter_holding_change=0.5,  # Increasing
        )
        score = analyze_fundamentals(data)
        assert score.total_score >= 5  # Should be STRONG BUY
        assert score.recommendation == "STRONG BUY"

    def test_poor_stock(self):
        """Test scoring for a stock with poor fundamentals."""
        data = FundamentalData(
            symbol="BAD",
            name="Bad Company",
            pe_ratio=60,  # Very high P/E
            pb_ratio=8,  # High P/B
            dividend_yield=0,  # No dividend
            roe=5,  # Low ROE
            roce=6,  # Low ROCE
            revenue_growth_3yr=2,  # Low growth
            profit_growth_3yr=-5,  # Negative growth
            debt_to_equity=3.0,  # High debt
            current_ratio=0.8,  # Poor liquidity
            promoter_holding=20,  # Low promoter holding
            promoter_holding_change=-5,  # Decreasing significantly
        )
        score = analyze_fundamentals(data)
        assert score.total_score <= -4  # Should be SELL or worse
        assert score.recommendation in ("SELL", "STRONG SELL")

    def test_average_stock(self):
        """Test scoring for an average stock."""
        data = FundamentalData(
            symbol="AVG",
            name="Average Company",
            pe_ratio=20,  # Average P/E
            pb_ratio=3,  # Average P/B
            dividend_yield=1.0,  # Low yield
            roe=14,  # Below good threshold
            roce=12,  # Average ROCE
            revenue_growth_3yr=8,  # Average growth
            profit_growth_3yr=8,  # Average growth
            debt_to_equity=1.0,  # Moderate debt
            current_ratio=1.5,  # Acceptable
            promoter_holding=50,  # Moderate
            promoter_holding_change=0,  # Stable
        )
        score = analyze_fundamentals(data)
        assert -1 <= score.total_score <= 4  # Should be around HOLD to BUY
        assert score.recommendation in ("HOLD", "BUY")

    def test_missing_debt_to_equity_does_not_award_low_debt_bonus(self):
        """Missing D/E (None) must score 0 and omit Debt/Equity line, whereas explicit 0.0 earns +2."""
        missing_de = FundamentalData(symbol="NODATA", pe_ratio=20.0, roe=20.0, roce=20.0)
        assert missing_de.debt_to_equity is None
        score_missing = analyze_fundamentals(missing_de)
        assert score_missing.financial_health_score == 0
        assert not any("Low debt" in note for note in score_missing.financial_health_notes)
        formatted = format_fundamentals_for_llm(missing_de, score_missing)
        assert "Debt/Equity:" not in formatted

        zero_de = FundamentalData(
            symbol="ZEROD", pe_ratio=20.0, roe=20.0, roce=20.0, debt_to_equity=0.0
        )
        score_zero = analyze_fundamentals(zero_de)
        assert score_zero.financial_health_score == 2
        assert any("Low debt" in note for note in score_zero.financial_health_notes)


class TestGate1FundamentalFilter:
    """Test deterministic Gate 1 quality & valuation screening helper."""

    @staticmethod
    def _quality_stock(**overrides) -> FundamentalData:
        defaults = {
            "symbol": "INFY",
            "market_cap": 650000.0,
            "pe_ratio": 22.0,
            "pe_5yr_median": 26.0,
            "sector_peer_pe": 28.0,
            "roce": 32.0,
            "roe": 28.0,
            "debt_to_equity": 0.12,
            "revenue_growth_3yr": 11.0,
            "profit_growth_3yr": 10.5,
            "sector": "IT",
            "industry": "Computers - Software",
        }
        defaults.update(overrides)
        return FundamentalData(**defaults)

    def test_gate1_passes_quality_non_financial_stock(self):
        res = evaluate_gate1_fundamentals(self._quality_stock())
        assert res.passed is True
        assert res.is_financial_sector is False
        assert all(res.checks.values())

    def test_gate1_rejects_below_threshold_or_missing_de(self):
        assert evaluate_gate1_fundamentals(self._quality_stock(market_cap=4999.0)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(roce=14.9)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(roe=14.9)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(debt_to_equity=0.51)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(debt_to_equity=None)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(revenue_growth_3yr=0.0)).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(profit_growth_3yr=-2.0)).passed is False
        assert evaluate_gate1_fundamentals(
            self._quality_stock(pe_ratio=35.0, pe_5yr_median=25.0, sector_peer_pe=28.0)
        ).passed is False
        assert evaluate_gate1_fundamentals(self._quality_stock(error="timeout")).passed is False

    def test_gate1_exempts_financial_and_nbfc_debt_to_equity(self):
        bank = self._quality_stock(
            symbol="HDFCBANK",
            sector="Financial Services",
            industry="Private Sector Bank",
            debt_to_equity=6.5,
        )
        res = evaluate_gate1_fundamentals(bank)
        assert res.is_financial_sector is True
        assert res.checks["debt_to_equity"] is True
        assert res.passed is True

    def test_gate1_pe_benchmark_optional_vs_required(self):
        no_bench = self._quality_stock(pe_5yr_median=None, sector_peer_pe=None)
        assert evaluate_gate1_fundamentals(no_bench, require_pe_benchmark=False).passed is True
        res_req = evaluate_gate1_fundamentals(no_bench, require_pe_benchmark=True)
        assert res_req.passed is False
        assert res_req.checks["valuation_pe"] is False

    def test_gate1_rejects_non_finite_metrics(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            res_pe = evaluate_gate1_fundamentals(
                self._quality_stock(pe_ratio=bad_val, pe_5yr_median=None, sector_peer_pe=None),
                require_pe_benchmark=False,
            )
            assert res_pe.passed is False
            assert res_pe.checks["valuation_pe"] is False

            assert (
                evaluate_gate1_fundamentals(self._quality_stock(market_cap=bad_val)).passed is False
            )
            assert evaluate_gate1_fundamentals(self._quality_stock(roce=bad_val)).passed is False
            assert evaluate_gate1_fundamentals(self._quality_stock(roe=bad_val)).passed is False
            assert (
                evaluate_gate1_fundamentals(self._quality_stock(revenue_growth_3yr=bad_val)).passed
                is False
            )
            assert (
                evaluate_gate1_fundamentals(self._quality_stock(profit_growth_3yr=bad_val)).passed
                is False
            )
            assert (
                evaluate_gate1_fundamentals(self._quality_stock(debt_to_equity=bad_val)).passed
                is False
            )

        # Non-finite benchmark must not satisfy relative PE check
        res_inf_bench = evaluate_gate1_fundamentals(
            self._quality_stock(pe_ratio=22.0, pe_5yr_median=float("inf"), sector_peer_pe=None),
            require_pe_benchmark=True,
        )
        assert res_inf_bench.passed is False
        assert res_inf_bench.checks["valuation_pe"] is False


class TestExtractSymbol:
    """Test symbol extraction from queries."""

    def test_extract_simple_query(self):
        """Test extracting symbol from simple queries."""
        assert extract_symbol("Is TCS a good buy?") == "TCS"
        assert extract_symbol("Tell me about RELIANCE") == "RELIANCE"
        assert extract_symbol("Fundamentals of HDFCBANK") == "HDFCBANK"

    def test_extract_lowercase(self):
        """Test that extraction works with lowercase."""
        result = extract_symbol("is reliance a good buy?")
        assert result.upper() == "RELIANCE"

    def test_extract_with_nse_prefix(self):
        """Test extraction with NSE: prefix."""
        assert extract_symbol("What about NSE:INFY?") == "INFY"

    def test_extract_complex_query(self):
        """Test extraction from complex queries."""
        # extract_symbol may return mapped symbols
        result = extract_symbol("Should I buy Infosys stock?")
        # INFY is the NSE symbol for Infosys
        assert result.upper() in ("INFOSYS", "INFY")


class TestScoreNotes:
    """Test that score notes are generated correctly."""

    def test_valuation_notes(self):
        """Test valuation notes are generated."""
        data = FundamentalData(
            symbol="TEST", pe_ratio=10, pb_ratio=1.5, dividend_yield=3
        )
        score = analyze_fundamentals(data)
        assert len(score.valuation_notes) > 0

    def test_profitability_notes(self):
        """Test profitability notes are generated."""
        data = FundamentalData(symbol="TEST", roe=25, roce=20)
        score = analyze_fundamentals(data)
        assert len(score.profitability_notes) > 0

    def test_financial_health_notes(self):
        """Test financial health notes are generated."""
        data = FundamentalData(symbol="TEST", debt_to_equity=0.2, current_ratio=3)
        score = analyze_fundamentals(data)
        assert len(score.financial_health_notes) > 0


class TestFundamentalAnalysisWorkflow:
    """Test settings-driven ScreenerAdapter wiring and injectable provider."""

    @pytest.mark.asyncio
    async def test_get_screener_adapter_uses_settings_db_path(self, tmp_path):
        custom_db = tmp_path / "custom_fundamentals.db"
        try:
            get_settings(force_reload=True, db_path=custom_db)
            adapter = get_screener_adapter()
            assert adapter.ledger.db_path == custom_db
        finally:
            await close_screener_adapter()
            get_settings(force_reload=True)

    @pytest.mark.asyncio
    async def test_get_screener_adapter_rejects_custom_db_path(self, tmp_path):
        """A1: the singleton accessor must refuse custom db_path overrides."""
        custom_db = tmp_path / "other_fundamentals.db"
        with pytest.raises(ValueError, match=r"only serves the default settings\.db_path"):
            get_screener_adapter(db_path=custom_db)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_node_concurrent_default_path_keeps_singleton_open(self):
        """A1: concurrent default-path fetches must share the singleton and never close it."""
        import src.agents.workflows.fundamental_analysis as fa

        class _RecordingAdapter:
            def __init__(self) -> None:
                self.close_calls = 0
                self.fetch_calls = 0

            async def get_fundamentals(self, symbol: str) -> FundamentalData:
                self.fetch_calls += 1
                await asyncio.sleep(0)  # force interleaving of the concurrent calls
                return FundamentalData(symbol=symbol, pe_ratio=21.0, roe=20.0, roce=23.0)

            async def close(self) -> None:
                self.close_calls += 1

        fake = _RecordingAdapter()
        prev_adapter, prev_db = fa._screener_adapter, fa._screener_adapter_db_path
        fa._screener_adapter = fake
        fake_path = get_settings().db_path
        fa._screener_adapter_db_path = Path(fake_path)
        try:
            state = {"query": "Analyze INFY", "symbol": "INFY", "error": None, "steps_completed": []}
            out1, out2 = await asyncio.gather(
                fetch_fundamentals_node(dict(state), config=None),
                fetch_fundamentals_node(dict(state), config=None),
            )
        finally:
            fa._screener_adapter, fa._screener_adapter_db_path = prev_adapter, prev_db

        assert out1["fundamentals"].pe_ratio == 21.0
        assert out2["fundamentals"].pe_ratio == 21.0
        assert fake.fetch_calls == 2
        assert fake.close_calls == 0

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_node_custom_db_path_uses_owned_adapter(self, tmp_path):
        """A1: a custom db_path must construct an owned adapter closed after use."""
        import src.agents.workflows.fundamental_analysis as fa

        created: list[dict] = []

        class _SpyAdapter:
            def __init__(self, ledger) -> None:
                self.closed = False
                created.append(ledger.__dict__ if hasattr(ledger, "__dict__") else {"ledger": ledger})

            async def get_fundamentals(self, symbol: str) -> FundamentalData:
                return FundamentalData(symbol=symbol, pe_ratio=19.0, roe=18.0)

            async def close(self) -> None:
                self.closed = True

        owned: list[_SpyAdapter] = []

        def _factory(ledger):
            adapter = _SpyAdapter(ledger)
            owned.append(adapter)
            return adapter

        custom_db = tmp_path / "owned_custom.db"
        prev_screener_cls = fa.ScreenerAdapter
        fa.ScreenerAdapter = _factory  # type: ignore[assignment]
        try:
            state = {"query": "Analyze INFY", "symbol": "INFY", "error": None, "steps_completed": []}
            out = await fetch_fundamentals_node(
                dict(state), config={"configurable": {"db_path": str(custom_db)}}
            )
        finally:
            fa.ScreenerAdapter = prev_screener_cls  # type: ignore[assignment]

        assert out["fundamentals"].pe_ratio == 19.0
        assert len(owned) == 1
        assert owned[0].closed is True

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_node_injectable_provider_and_rate_limit(self):
        class GoodProvider:
            async def get_fundamentals(self, symbol: str) -> FundamentalData:
                return FundamentalData(symbol=symbol, pe_ratio=20.0, roe=22.0, roce=24.0)

        provider = GoodProvider()
        assert isinstance(provider, FundamentalDataProvider)
        state = {"query": "Analyze INFY", "symbol": "INFY", "error": None, "steps_completed": []}
        out = await fetch_fundamentals_node(state, config={"configurable": {"fundamental_provider": provider}})
        assert out["fundamentals"].pe_ratio == 20.0
        assert out["score"].total_score > 0

        # Rate-limit exception from provider degrades gracefully into fundamentals.error
        rate_limited = AsyncMock(spec=FundamentalDataProvider)
        rate_limited.get_fundamentals.side_effect = ScreenerRateLimitError("429 cooldown")
        out_err = await fetch_fundamentals_node(state, config={"configurable": {"fundamental_provider": rate_limited}})
        assert out_err["fundamentals"].error == "429 cooldown"
        assert out_err["score"].total_score == 0

        # Stale schema error also produces zero score cleanly
        stale_provider = AsyncMock(spec=FundamentalDataProvider)
        stale_provider.get_fundamentals.return_value = FundamentalData(symbol="INFY", error=STALE_SCHEMA_ERROR)
        out_stale = await fetch_fundamentals_node(state, config={"configurable": {"fundamental_provider": stale_provider}})
        assert out_stale["fundamentals"].error == STALE_SCHEMA_ERROR
        assert out_stale["score"].total_score == 0
