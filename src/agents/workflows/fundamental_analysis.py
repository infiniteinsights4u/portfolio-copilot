"""Fundamental Analysis Agent using screener.in data, news, and LLM synthesis."""

import math
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from src.agents.tools.news_tools import (
    ensure_news_indexed,
    get_news_context_string,
    search_stock_news,
)
from src.agents.tools.symbol_tools import extract_symbol
from src.config.settings import get_settings
from src.data.providers.base import FundamentalDataProvider
from src.data.providers.screener_adapter import ScreenerAdapter, ScreenerRateLimitError
from src.data.scrapers.screener import FundamentalData
from src.mcp.kite_client import KiteClient
from src.storage.ledger import SQLiteLedger


def replace_value(current: Any, new: Any) -> Any:
    """Reducer that replaces the current value with the new one."""
    return new


class FundamentalAnalysisState(TypedDict):
    """State schema for fundamental analysis workflow."""

    query: str
    symbol: Annotated[str, replace_value]
    fundamentals: Annotated[Any, replace_value]  # FundamentalData
    score: Annotated[Any, replace_value]  # FundamentalScore
    in_portfolio: Annotated[bool, replace_value]
    holding_qty: Annotated[int, replace_value]
    holding_avg_price: Annotated[float, replace_value]
    holding_pnl: Annotated[float, replace_value]
    holding_value: Annotated[float, replace_value]
    news_articles: Annotated[list, replace_value]
    response: Annotated[str, replace_value]
    error: Annotated[str | None, replace_value]
    steps_completed: Annotated[list, operator.add]


@dataclass
class FundamentalScore:
    """Scoring breakdown for fundamental analysis."""

    valuation_score: int = 0  # -2 to +2
    profitability_score: int = 0  # -2 to +2
    growth_score: int = 0  # -2 to +2
    financial_health_score: int = 0  # -2 to +2
    promoter_score: int = 0  # -2 to +2

    valuation_notes: list[str] = field(default_factory=list)
    profitability_notes: list[str] = field(default_factory=list)
    growth_notes: list[str] = field(default_factory=list)
    financial_health_notes: list[str] = field(default_factory=list)
    promoter_notes: list[str] = field(default_factory=list)

    @property
    def total_score(self) -> int:
        """Total score from -10 to +10."""
        return (
            self.valuation_score
            + self.profitability_score
            + self.growth_score
            + self.financial_health_score
            + self.promoter_score
        )

    @property
    def recommendation(self) -> str:
        """Get recommendation based on total score."""
        score = self.total_score
        if score >= 5:
            return "STRONG BUY"
        elif score >= 2:
            return "BUY"
        elif score >= -1:
            return "HOLD"
        elif score >= -4:
            return "SELL"
        else:
            return "STRONG SELL"


def analyze_fundamentals(data: FundamentalData) -> FundamentalScore:
    """Analyze fundamental data and generate scores.

    Scoring criteria:
    - Each category scores from -2 (very bad) to +2 (excellent)
    - Total score ranges from -10 to +10
    """
    score = FundamentalScore()

    # 1. Valuation Analysis
    if data.pe_ratio > 0:
        if data.pe_ratio < 15:
            score.valuation_score += 2
            score.valuation_notes.append(f"Attractive P/E of {data.pe_ratio:.1f}")
        elif data.pe_ratio < 25:
            score.valuation_score += 1
            score.valuation_notes.append(f"Fair P/E of {data.pe_ratio:.1f}")
        elif data.pe_ratio < 40:
            score.valuation_notes.append(f"P/E of {data.pe_ratio:.1f} is on the higher side")
        else:
            score.valuation_score -= 1
            score.valuation_notes.append(f"Expensive P/E of {data.pe_ratio:.1f}")

    if data.pb_ratio > 0:
        if data.pb_ratio < 2:
            score.valuation_score += 1
            score.valuation_notes.append(f"Good P/B of {data.pb_ratio:.1f}")
        elif data.pb_ratio > 5:
            score.valuation_score -= 1
            score.valuation_notes.append(f"High P/B of {data.pb_ratio:.1f}")

    if data.dividend_yield > 2:
        score.valuation_score += 1
        score.valuation_notes.append(f"Good dividend yield of {data.dividend_yield:.1f}%")

    # Cap valuation score
    score.valuation_score = max(-2, min(2, score.valuation_score))

    # 2. Profitability Analysis
    if data.roe > 0:
        if data.roe >= 20:
            score.profitability_score += 2
            score.profitability_notes.append(f"Excellent ROE of {data.roe:.1f}%")
        elif data.roe >= 15:
            score.profitability_score += 1
            score.profitability_notes.append(f"Good ROE of {data.roe:.1f}%")
        elif data.roe >= 10:
            score.profitability_notes.append(f"Moderate ROE of {data.roe:.1f}%")
        else:
            score.profitability_score -= 1
            score.profitability_notes.append(f"Low ROE of {data.roe:.1f}%")

    if data.roce > 0:
        if data.roce >= 20:
            score.profitability_score += 1
            score.profitability_notes.append(f"Strong ROCE of {data.roce:.1f}%")
        elif data.roce < 10:
            score.profitability_score -= 1
            score.profitability_notes.append(f"Weak ROCE of {data.roce:.1f}%")

    # Cap profitability score
    score.profitability_score = max(-2, min(2, score.profitability_score))

    # 3. Growth Analysis
    if data.revenue_growth_3yr > 0:
        if data.revenue_growth_3yr >= 15:
            score.growth_score += 1
            score.growth_notes.append(
                f"Strong revenue growth of {data.revenue_growth_3yr:.1f}% (3yr)"
            )
        elif data.revenue_growth_3yr < 5:
            score.growth_score -= 1
            score.growth_notes.append(
                f"Slow revenue growth of {data.revenue_growth_3yr:.1f}% (3yr)"
            )

    if data.profit_growth_3yr > 0:
        if data.profit_growth_3yr >= 15:
            score.growth_score += 1
            score.growth_notes.append(
                f"Strong profit growth of {data.profit_growth_3yr:.1f}% (3yr)"
            )
        elif data.profit_growth_3yr < 5:
            score.growth_score -= 1
            score.growth_notes.append(
                f"Slow profit growth of {data.profit_growth_3yr:.1f}% (3yr)"
            )

    # Cap growth score
    score.growth_score = max(-2, min(2, score.growth_score))

    # 4. Financial Health Analysis
    if data.debt_to_equity is not None and data.debt_to_equity >= 0:
        if data.debt_to_equity < 0.5:
            score.financial_health_score += 2
            score.financial_health_notes.append(
                f"Low debt with D/E of {data.debt_to_equity:.2f}"
            )
        elif data.debt_to_equity < 1:
            score.financial_health_score += 1
            score.financial_health_notes.append(
                f"Manageable debt with D/E of {data.debt_to_equity:.2f}"
            )
        elif data.debt_to_equity < 2:
            score.financial_health_notes.append(f"D/E ratio of {data.debt_to_equity:.2f}")
        else:
            score.financial_health_score -= 2
            score.financial_health_notes.append(
                f"High debt with D/E of {data.debt_to_equity:.2f}"
            )
    elif data.debt_to_equity is None:
        score.financial_health_notes.append("Debt/Equity unavailable (not scored)")

    if data.current_ratio > 0:
        if data.current_ratio >= 2:
            score.financial_health_score += 1
            score.financial_health_notes.append(
                f"Strong liquidity with current ratio of {data.current_ratio:.1f}"
            )
        elif data.current_ratio < 1:
            score.financial_health_score -= 1
            score.financial_health_notes.append(
                f"Liquidity concern with current ratio of {data.current_ratio:.1f}"
            )

    # Cap financial health score
    score.financial_health_score = max(-2, min(2, score.financial_health_score))

    # 5. Promoter Holding Analysis
    if data.promoter_holding > 0:
        if data.promoter_holding >= 60:
            score.promoter_score += 1
            score.promoter_notes.append(
                f"Strong promoter holding of {data.promoter_holding:.1f}%"
            )
        elif data.promoter_holding < 30:
            score.promoter_score -= 1
            score.promoter_notes.append(
                f"Low promoter holding of {data.promoter_holding:.1f}%"
            )

    if data.promoter_holding_change != 0:
        if data.promoter_holding_change > 0:
            score.promoter_score += 1
            score.promoter_notes.append(
                f"Promoters increasing stake by {data.promoter_holding_change:.1f}%"
            )
        elif data.promoter_holding_change < -2:
            score.promoter_score -= 1
            score.promoter_notes.append(
                f"Promoters reducing stake by {abs(data.promoter_holding_change):.1f}%"
            )

    # Cap promoter score
    score.promoter_score = max(-2, min(2, score.promoter_score))

    return score


_FINANCIAL_SECTOR_KEYWORDS: tuple[str, ...] = (
    "bank",
    "nbfc",
    "financial",
    "finance",
    "insurance",
    "fintech",
    "capital market",
    "broking",
    "asset management",
)


@dataclass
class Gate1FilterResult:
    """Deterministic Gate 1 (Fundamental Quality & Valuation) evaluation."""

    symbol: str
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    is_financial_sector: bool = False


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_financial_or_nbfc(data: FundamentalData) -> bool:
    text = f"{data.sector} {data.industry}".lower()
    return any(kw in text for kw in _FINANCIAL_SECTOR_KEYWORDS)


def evaluate_gate1_fundamentals(
    data: FundamentalData,
    *,
    min_market_cap_cr: float = 5000.0,
    min_roce_pct: float = 15.0,
    min_roe_pct: float = 15.0,
    max_debt_to_equity: float = 0.5,
    require_pe_benchmark: bool = False,
    pe_5yr_median: float | None = None,
    sector_peer_pe: float | None = None,
) -> Gate1FilterResult:
    """Apply Plan Gate 1 hard quality & valuation filters deterministically."""
    symbol = data.symbol.strip().upper()
    if data.error:
        return Gate1FilterResult(
            symbol=symbol,
            passed=False,
            checks={"no_error": False},
            reasons=[f"Fundamental data unavailable/error: {data.error}"],
        )

    is_fin = _is_financial_or_nbfc(data)
    checks: dict[str, bool] = {"no_error": True}
    reasons: list[str] = []

    # 1. Market Cap >= ₹5,000 Cr
    mcap_ok = _is_finite_number(data.market_cap) and data.market_cap >= min_market_cap_cr
    checks["market_cap"] = mcap_ok
    if _is_finite_number(data.market_cap):
        reasons.append(
            f"Market Cap ₹{data.market_cap:,.0f} Cr {'meets' if mcap_ok else 'below'} ₹{min_market_cap_cr:,.0f} Cr"
        )
    else:
        reasons.append(f"Market Cap {data.market_cap} invalid/non-finite")

    # 2. ROCE >= 15% and ROE >= 15%
    roce_ok = _is_finite_number(data.roce) and data.roce >= min_roce_pct
    checks["roce"] = roce_ok
    if _is_finite_number(data.roce):
        reasons.append(f"ROCE {data.roce:.1f}% {'meets' if roce_ok else 'below'} {min_roce_pct:.1f}%")
    else:
        reasons.append(f"ROCE {data.roce} invalid/non-finite")

    roe_ok = _is_finite_number(data.roe) and data.roe >= min_roe_pct
    checks["roe"] = roe_ok
    if _is_finite_number(data.roe):
        reasons.append(f"ROE {data.roe:.1f}% {'meets' if roe_ok else 'below'} {min_roe_pct:.1f}%")
    else:
        reasons.append(f"ROE {data.roe} invalid/non-finite")

    # 3. Debt/Equity <= 0.5 (excluding financials/NBFCs; fail-closed if missing)
    if is_fin:
        de_ok = True
        checks["debt_to_equity"] = True
        reasons.append("Debt/Equity check exempted for financial/NBFC sector")
    elif data.debt_to_equity is None:
        de_ok = False
        checks["debt_to_equity"] = False
        reasons.append("Debt/Equity unavailable (cannot verify <= 0.50)")
    elif not _is_finite_number(data.debt_to_equity):
        de_ok = False
        checks["debt_to_equity"] = False
        reasons.append(f"Debt/Equity {data.debt_to_equity} invalid/non-finite")
    else:
        de_ok = 0.0 <= data.debt_to_equity <= max_debt_to_equity
        checks["debt_to_equity"] = de_ok
        reasons.append(
            f"Debt/Equity {data.debt_to_equity:.2f} {'meets' if de_ok else 'exceeds'} {max_debt_to_equity:.2f}"
        )

    # 4. Positive 3-year revenue and profit growth
    rev_ok = _is_finite_number(data.revenue_growth_3yr) and data.revenue_growth_3yr > 0.0
    checks["revenue_growth_3yr"] = rev_ok
    if _is_finite_number(data.revenue_growth_3yr):
        reasons.append(
            f"3Y Revenue growth {data.revenue_growth_3yr:.1f}% ({'positive' if rev_ok else 'non-positive'})"
        )
    else:
        reasons.append(f"3Y Revenue growth {data.revenue_growth_3yr} invalid/non-finite")

    prof_ok = _is_finite_number(data.profit_growth_3yr) and data.profit_growth_3yr > 0.0
    checks["profit_growth_3yr"] = prof_ok
    if _is_finite_number(data.profit_growth_3yr):
        reasons.append(
            f"3Y Profit growth {data.profit_growth_3yr:.1f}% ({'positive' if prof_ok else 'non-positive'})"
        )
    else:
        reasons.append(f"3Y Profit growth {data.profit_growth_3yr} invalid/non-finite")

    # 5. Valuation below 5-year median P/E or sector peer average (when available)
    med_pe = pe_5yr_median if pe_5yr_median is not None else data.pe_5yr_median
    peer_pe = sector_peer_pe if sector_peer_pe is not None else data.sector_peer_pe
    benchmarks = [b for b in (med_pe, peer_pe) if _is_finite_number(b) and b > 0]
    if not _is_finite_number(data.pe_ratio) or data.pe_ratio <= 0:
        pe_ok = False
        reasons.append(f"P/E {data.pe_ratio} invalid/non-positive")
    elif benchmarks:
        pe_ok = any(data.pe_ratio < b for b in benchmarks)
        reasons.append(
            f"P/E {data.pe_ratio:.1f} {'below' if pe_ok else 'above'} benchmark(s) {benchmarks}"
        )
    elif require_pe_benchmark:
        pe_ok = False
        reasons.append("5Y median P/E and sector peer P/E unavailable (required)")
    else:
        pe_ok = True
        reasons.append("5Y median P/E and sector peer P/E unavailable (optional relative check skipped)")
    checks["valuation_pe"] = pe_ok

    passed = all(checks.values())
    return Gate1FilterResult(
        symbol=symbol,
        passed=passed,
        checks=checks,
        reasons=reasons,
        is_financial_sector=is_fin,
    )


def format_fundamentals_for_llm(data: FundamentalData, score: FundamentalScore) -> str:
    """Format fundamental data as context for LLM."""
    lines = []

    lines.append(f"Company: {data.name or data.symbol}")
    lines.append(f"Symbol: {data.symbol}")
    lines.append("")

    if data.error:
        lines.append(f"Error fetching data: {data.error}")
        return "\n".join(lines)

    lines.append("KEY METRICS:")
    if data.market_cap > 0:
        lines.append(f"- Market Cap: ₹{data.market_cap:,.0f} Cr")
    if data.current_price > 0:
        lines.append(f"- Current Price: ₹{data.current_price:,.2f}")
    if data.pe_ratio > 0:
        lines.append(f"- P/E Ratio: {data.pe_ratio:.1f}")
    if data.pb_ratio > 0:
        lines.append(f"- P/B Ratio: {data.pb_ratio:.1f}")
    if data.dividend_yield > 0:
        lines.append(f"- Dividend Yield: {data.dividend_yield:.1f}%")
    if data.roe > 0:
        lines.append(f"- ROE: {data.roe:.1f}%")
    if data.roce > 0:
        lines.append(f"- ROCE: {data.roce:.1f}%")
    if data.debt_to_equity is not None and data.debt_to_equity >= 0:
        lines.append(f"- Debt/Equity: {data.debt_to_equity:.2f}")
    if data.promoter_holding > 0:
        lines.append(f"- Promoter Holding: {data.promoter_holding:.1f}%")
        if data.promoter_holding_change != 0:
            lines.append(f"- Promoter Holding Change: {data.promoter_holding_change:+.1f}%")

    if data.high_52w > 0 and data.low_52w > 0:
        lines.append(f"- 52W High: ₹{data.high_52w:,.2f}")
        lines.append(f"- 52W Low: ₹{data.low_52w:,.2f}")

    lines.append("")
    lines.append("QUANTITATIVE ANALYSIS:")
    lines.append(f"- Total Score: {score.total_score}/10")
    lines.append(f"- System Recommendation: {score.recommendation}")
    lines.append("")
    lines.append("Score Breakdown:")
    lines.append(f"- Valuation: {score.valuation_score:+d} ({', '.join(score.valuation_notes) or 'N/A'})")
    lines.append(f"- Profitability: {score.profitability_score:+d} ({', '.join(score.profitability_notes) or 'N/A'})")
    lines.append(f"- Growth: {score.growth_score:+d} ({', '.join(score.growth_notes) or 'N/A'})")
    lines.append(f"- Financial Health: {score.financial_health_score:+d} ({', '.join(score.financial_health_notes) or 'N/A'})")
    lines.append(f"- Promoter Activity: {score.promoter_score:+d} ({', '.join(score.promoter_notes) or 'N/A'})")

    if data.pros or data.cons:
        lines.append("")
        lines.append("SCREENER.IN ANALYSIS:")
        if data.pros:
            lines.append("Strengths:")
            for pro in data.pros:
                lines.append(f"  + {pro}")
        if data.cons:
            lines.append("Concerns:")
            for con in data.cons:
                lines.append(f"  - {con}")

    return "\n".join(lines)


# Node functions for LangGraph workflow

async def extract_symbol_node(state: FundamentalAnalysisState) -> dict[str, Any]:
    """Node: Extract stock symbol from query."""
    query = state.get("query", "")
    symbol = state.get("symbol", "")

    if not symbol:
        symbol = extract_symbol(query)

    if not symbol:
        return {
            "error": "Could not identify stock symbol from query. Please specify a stock symbol.",
            "steps_completed": ["extract_symbol"],
        }

    return {
        "symbol": symbol.upper(),
        "steps_completed": ["extract_symbol"],
    }


_screener_adapter: ScreenerAdapter | None = None
_screener_adapter_db_path: Path | None = None


def get_screener_adapter(db_path: str | Path | None = None) -> ScreenerAdapter:
    """Get or create the process-wide singleton ScreenerAdapter.

    The singleton is only used for the default ``settings.db_path`` database and
    is intentionally kept open until :func:`close_screener_adapter` runs at
    application shutdown. A ``db_path`` override is NOT supported here because
    closing an async adapter from this synchronous accessor would be unsafe
    under concurrent use; callers must construct an owned local
    :class:`ScreenerAdapter` for custom database paths instead.
    """
    global _screener_adapter, _screener_adapter_db_path
    target_db = Path(db_path) if db_path is not None else get_settings().db_path
    default_db = get_settings().db_path
    if Path(target_db) != Path(default_db):
        msg = (
            "get_screener_adapter() only serves the default settings.db_path; "
            "construct an owned ScreenerAdapter for custom db_path overrides."
        )
        raise ValueError(msg)
    if _screener_adapter is None or _screener_adapter_db_path != target_db:
        _screener_adapter = ScreenerAdapter(ledger=SQLiteLedger(target_db))
        _screener_adapter_db_path = target_db
    return _screener_adapter


async def close_screener_adapter() -> None:
    """Close and reset the cached ScreenerAdapter if initialized."""
    global _screener_adapter, _screener_adapter_db_path
    if _screener_adapter is not None:
        await _screener_adapter.close()
        _screener_adapter = None
        _screener_adapter_db_path = None


async def fetch_fundamentals_node(
    state: FundamentalAnalysisState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Node: Fetch fundamental data using cached ScreenerAdapter or injected provider."""
    symbol = state.get("symbol")

    if not symbol or state.get("error"):
        return {
            "steps_completed": ["fetch_fundamentals"],
        }

    configurable = (config or {}).get("configurable", {})
    injected_provider: FundamentalDataProvider | None = configurable.get("fundamental_provider")

    custom_db = configurable.get("db_path")
    default_db = Path(get_settings().db_path)

    try:
        if injected_provider is not None:
            fundamentals = await injected_provider.get_fundamentals(symbol)
        elif custom_db is not None and Path(custom_db) != default_db:
            # Non-default database: construct an owned adapter and close it after use.
            adapter = ScreenerAdapter(ledger=SQLiteLedger(Path(custom_db)))
            try:
                fundamentals = await adapter.get_fundamentals(symbol)
            finally:
                await adapter.close()
        else:
            # Default database: shared singleton stays open until shutdown
            # (close_screener_adapter()); do NOT close it here.
            adapter = get_screener_adapter()
            fundamentals = await adapter.get_fundamentals(symbol)
    except ScreenerRateLimitError as exc:
        fundamentals = FundamentalData(symbol=symbol.upper(), error=str(exc))
    except Exception as exc:
        fundamentals = FundamentalData(symbol=symbol.upper(), error=str(exc))

    score = analyze_fundamentals(fundamentals) if not fundamentals.error else FundamentalScore()

    return {
        "fundamentals": fundamentals,
        "score": score,
        "steps_completed": ["fetch_fundamentals"],
    }


async def check_holdings_node(
    state: FundamentalAnalysisState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Node: Check if user holds this stock."""
    client: KiteClient | None = (config or {}).get("configurable", {}).get("kite_client")
    symbol = state.get("symbol", "").upper()

    if state.get("error"):
        return {
            "steps_completed": ["check_holdings"],
        }

    if client is None:
        return {
            "in_portfolio": False,
            "steps_completed": ["check_holdings"],
        }

    try:
        holdings = await client.get_holdings()
        for h in holdings:
            if h.get("tradingsymbol", "").upper() == symbol:
                return {
                    "in_portfolio": True,
                    "holding_qty": h.get("quantity", 0),
                    "holding_avg_price": h.get("average_price", 0),
                    "holding_pnl": h.get("pnl", 0),
                    "holding_value": h.get("quantity", 0) * h.get("last_price", 0),
                    "steps_completed": ["check_holdings"],
                }
    except Exception:
        pass

    return {
        "in_portfolio": False,
        "steps_completed": ["check_holdings"],
    }


async def fetch_news_node(state: FundamentalAnalysisState) -> dict[str, Any]:
    """Node: Fetch recent news about the stock."""
    symbol = state.get("symbol", "")

    if not symbol or state.get("error"):
        return {
            "news_articles": [],
            "steps_completed": ["fetch_news"],
        }

    # Ensure news is indexed
    await ensure_news_indexed([symbol])

    # Search for news
    news_articles = search_stock_news([symbol], top_k=5)

    return {
        "news_articles": news_articles,
        "steps_completed": ["fetch_news"],
    }


async def generate_analysis_node(state: FundamentalAnalysisState) -> dict[str, Any]:
    """Node: Generate comprehensive analysis using LLM."""
    query = state.get("query", "")
    fundamentals = state.get("fundamentals")
    score = state.get("score") or FundamentalScore()
    in_portfolio = state.get("in_portfolio", False)
    holding_qty = state.get("holding_qty", 0)
    holding_avg_price = state.get("holding_avg_price", 0)
    holding_pnl = state.get("holding_pnl", 0)
    holding_value = state.get("holding_value", 0)
    news_articles = state.get("news_articles", [])

    # Handle errors
    if state.get("error"):
        return {
            "response": f"## Analysis Error\n\n{state['error']}",
            "steps_completed": ["generate_analysis"],
        }

    # Format holdings info
    holdings_text = "User does not currently hold this stock."
    if in_portfolio:
        holdings_text = f"""User's Position:
- Quantity: {holding_qty} shares
- Average Price: ₹{holding_avg_price:.2f}
- Current Value: ₹{holding_value:,.2f}
- P&L: ₹{holding_pnl:,.2f}"""

    # Format fundamentals
    fundamentals_text = "Fundamental data not available."
    if fundamentals and not fundamentals.error:
        fundamentals_text = format_fundamentals_for_llm(fundamentals, score)
    elif fundamentals and fundamentals.error:
        fundamentals_text = f"Error fetching fundamentals: {fundamentals.error}"

    # Format news
    news_text = get_news_context_string(news_articles)

    prompt = f"""You are a financial analyst providing fundamental analysis for Indian stocks.

User Query: {query}

{holdings_text}

FUNDAMENTAL DATA FROM SCREENER.IN:
{fundamentals_text}

RECENT NEWS:
{news_text}

Based on the fundamental data, news, and the user's query, provide a comprehensive analysis that:

1. **Summary**: Brief overview of the company and current state
2. **Fundamental Analysis**: Comment on valuation, profitability, growth, and financial health
3. **News Impact**: How recent news might affect the stock
4. **Recommendation**: Clear recommendation (Strong Buy/Buy/Hold/Sell/Strong Sell) with reasoning
5. **Risk Factors**: Key risks to consider
6. **Action Items**: What should the user do based on whether they hold this stock or not

Format the response in clean markdown. Be direct and actionable.
Keep the analysis concise but comprehensive (under 500 words).

IMPORTANT: This is for informational purposes only, not financial advice."""

    try:
        from src.llm.factory import get_simple_provider

        provider = get_simple_provider()
        analysis = await provider.complete(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
        )

        if not analysis:
            analysis = "## Analysis Error\n\nReceived empty response from AI model"

    except Exception as e:
        analysis = f"## Analysis Error\n\nUnable to generate analysis: {e}"

    return {
        "response": analysis,
        "steps_completed": ["generate_analysis"],
    }


def should_continue(state: FundamentalAnalysisState) -> str:
    """Determine if workflow should continue or skip to analysis."""
    if state.get("error"):
        return "generate_analysis"
    return "continue"


def create_fundamental_analysis_graph() -> StateGraph:
    """Create the Fundamental Analysis workflow graph."""
    workflow = StateGraph(FundamentalAnalysisState)

    # Add nodes
    workflow.add_node("extract_symbol", extract_symbol_node)
    workflow.add_node("fetch_fundamentals", fetch_fundamentals_node)
    workflow.add_node("check_holdings", check_holdings_node)
    workflow.add_node("fetch_news", fetch_news_node)
    workflow.add_node("generate_analysis", generate_analysis_node)

    # Define edges
    workflow.set_entry_point("extract_symbol")

    workflow.add_conditional_edges(
        "extract_symbol",
        should_continue,
        {
            "continue": "fetch_fundamentals",
            "generate_analysis": "generate_analysis",
        },
    )

    workflow.add_edge("fetch_fundamentals", "check_holdings")
    workflow.add_edge("check_holdings", "fetch_news")
    workflow.add_edge("fetch_news", "generate_analysis")
    workflow.add_edge("generate_analysis", END)

    return workflow.compile()


class FundamentalAnalysisAgent:
    """Agent for fundamental stock analysis with news integration."""

    def __init__(
        self,
        kite_client: KiteClient | None = None,
        fundamental_provider: FundamentalDataProvider | None = None,
    ):
        self._client = kite_client
        self._fundamental_provider = fundamental_provider
        self._graph = create_fundamental_analysis_graph()

    async def analyze(self, query: str, symbol: str | None = None) -> str:
        """Run fundamental analysis for a stock.

        Args:
            query: User query like "Is Reliance a good buy?"
            symbol: Optional explicit symbol

        Returns:
            Comprehensive analysis report
        """
        initial_state = {
            "query": query,
            "symbol": symbol or "",
            "fundamentals": None,
            "score": None,
            "in_portfolio": False,
            "holding_qty": 0,
            "holding_avg_price": 0,
            "holding_pnl": 0,
            "holding_value": 0,
            "news_articles": [],
            "response": "",
            "error": None,
            "steps_completed": [],
        }

        configurable: dict[str, Any] = {}
        if self._client is not None:
            configurable["kite_client"] = self._client
        if self._fundamental_provider is not None:
            configurable["fundamental_provider"] = self._fundamental_provider

        config = {"configurable": configurable}

        final_state = await self._graph.ainvoke(initial_state, config)

        return final_state.get("response", "Unable to complete analysis")


async def run_fundamental_analysis(
    kite_client: KiteClient,
    query: str,
    symbol: str | None = None,
    fundamental_provider: FundamentalDataProvider | None = None,
) -> dict[str, Any]:
    """Convenience function to run fundamental analysis.

    Args:
        kite_client: KiteClient instance
        query: User query
        symbol: Optional explicit symbol
        fundamental_provider: Optional FundamentalDataProvider override

    Returns:
        Dict with response and metadata
    """
    agent = FundamentalAnalysisAgent(kite_client, fundamental_provider=fundamental_provider)
    response = await agent.analyze(query, symbol)
    return {
        "response": response,
        "agent_used": "Fundamental Analysis Agent",
    }
