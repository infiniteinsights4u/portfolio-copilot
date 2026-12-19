"""Deterministic pure-Python RiskGuard and Dual-Cap Position Sizer.

This module implements the complete 100% deterministic, zero-LLM risk validator
and position sizing engine for Zerodha CNC equity dip-investing as specified in:
- NSE Tick Size Revision Circular NSE/CMTR/67133
- Zerodha GTT Terms & Conditions Clause 1.6
- Dual-Cap Volatility Sizing: min(Q_risk, Q_capital)
- Market Protection (MPP) Limit Buffers (+0.50% Buy Limit, -1.50% SL Limit, -0.20% Target Limit)
- Live Circuit Limits Clamping
- 10% Single-Stock & 25% Sector Concentration Ceilings
- Pending-GTT Cash Commitment Reservation
- 30-Second Duplicate Order Suppression
- BSE Corporate Action Blackout (Board meetings within 5 days, splits/bonuses/rights/dividends > 2%)
- Stage-2 CNC Holdings Verification (quantity >= sell_qty)
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import structlog

from src.config.settings import (
    DEFAULT_DUPLICATE_ORDER_WINDOW_SEC,
    DEFAULT_MAX_POSITION_SIZE_PCT,
    DEFAULT_MAX_RISK_PER_TRADE_PCT,
    DEFAULT_MAX_SECTOR_SIZE_PCT,
)
from src.data.scrapers.dividend import extract_dividend_amount as _shared_dividend_amount

if TYPE_CHECKING:
    from src.storage.ledger import SQLiteLedger

logger = structlog.get_logger(__name__)

VALID_NSE_TICK_SIZES: frozenset[float] = frozenset({0.01, 0.05, 0.10, 0.50, 1.00, 5.00})

def _is_finite_number(val: Any) -> bool:
    """Return True if val is a finite int/float and not a bool."""
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _add_rejection(
    rejection_reasons: list[RejectionReason],
    rejection_details: list[str],
    reason: RejectionReason,
    detail: str | None = None,
) -> None:
    """Append a RejectionReason once (preserving order) and record its diagnostic detail."""
    if reason not in rejection_reasons:
        rejection_reasons.append(reason)
    if detail:
        rejection_details.append(detail)


class GTTStage(StrEnum):
    """GTT Order lifecycle stages."""

    STAGE_1_BUY_DIP = "STAGE_1_BUY_DIP"
    STAGE_2_SELL_OCO = "STAGE_2_SELL_OCO"


class RejectionReason(StrEnum):
    """Explicit enum-based rejection reasons emitted by RiskGuard."""

    INVALID_TICK_SIZE = "INVALID_TICK_SIZE"
    CLAUSE_1_6_PROXIMITY_VIOLATION = "CLAUSE_1_6_PROXIMITY_VIOLATION"
    CIRCUIT_LIMIT_BREACH = "CIRCUIT_LIMIT_BREACH"
    CAPITAL_CAP_EXCEEDED = "CAPITAL_CAP_EXCEEDED"
    SECTOR_CAP_EXCEEDED = "SECTOR_CAP_EXCEEDED"
    INSUFFICIENT_CASH_PENDING_GTT = "INSUFFICIENT_CASH_PENDING_GTT"
    DUPLICATE_ORDER_SUPPRESSED = "DUPLICATE_ORDER_SUPPRESSED"
    CORPORATE_ACTION_BLACKOUT = "CORPORATE_ACTION_BLACKOUT"
    STAGE_2_INSUFFICIENT_HOLDINGS = "STAGE_2_INSUFFICIENT_HOLDINGS"
    INVALID_PRICE_GEOMETRY = "INVALID_PRICE_GEOMETRY"
    ZERO_QUANTITY_SIZED = "ZERO_QUANTITY_SIZED"


# ── Dynamic NSE Tick Size (NSE Circular NSE/CMTR/67133) ────────────────────────


def get_nse_dynamic_tick_size(price: float) -> float:
    """Return the statutory NSE cash segment tick size based on price band.

    Bands:
    - Below ₹250.00: ₹0.01
    - ₹250.00 to ₹1,000.00: ₹0.05
    - > ₹1,000.00 to ₹5,000.00: ₹0.10
    - > ₹5,000.00 to ₹10,000.00: ₹0.50
    - > ₹10,000.00 to ₹20,000.00: ₹1.00
    - Above ₹20,000.00: ₹5.00
    """
    if price < 250.0:
        return 0.01
    if price <= 1000.0:
        return 0.05
    if price <= 5000.0:
        return 0.10
    if price <= 10000.0:
        return 0.50
    if price <= 20000.0:
        return 1.00
    return 5.00


def round_to_tick(
    price: float,
    tick_size: float,
    rounding: str = ROUND_HALF_UP,
) -> float:
    """Round a price to the nearest tick increment using Decimal precision."""
    if isinstance(price, bool) or not math.isfinite(price):
        raise ValueError(f"price must be finite, got {price}")
    if isinstance(tick_size, bool) or not math.isfinite(tick_size) or tick_size <= 0.0:
        raise ValueError(f"tick_size must be finite and positive, got {tick_size}")

    d_price = Decimal(str(price))
    d_tick = Decimal(str(tick_size))
    units = (d_price / d_tick).quantize(Decimal(1), rounding=rounding)
    rounded = units * d_tick

    # Determine decimal places safely (handles scientific notation like 1e-5 and integer ticks >= 10)
    exp = d_tick.normalize().as_tuple().exponent
    decimals = max(0, -exp) if isinstance(exp, int) else 0
    return round(float(rounded), decimals)


def is_tick_aligned(price: float, tick_size: float, tolerance: float = 1e-5) -> bool:
    """Verify whether a price conforms to the required tick increment."""
    if (
        isinstance(price, bool)
        or isinstance(tick_size, bool)
        or not math.isfinite(price)
        or not math.isfinite(tick_size)
        or tick_size <= 0.0
        or not math.isfinite(tolerance)
        or tolerance <= 0.0
    ):
        return False
    effective_tol = min(tolerance, tick_size * 0.1)
    expected = round_to_tick(price, tick_size)
    return abs(price - expected) < effective_tol


def _add_trading_days(start_date: date, trading_days: int) -> date:
    """Advance start_date by ``trading_days`` Mon-Fri trading sessions."""
    if trading_days <= 0:
        return start_date
    current = start_date
    added = 0
    while added < trading_days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current


def _subtract_trading_days(start_date: date, trading_days: int) -> date:
    """Move start_date back by ``trading_days`` Mon-Fri trading sessions."""
    if trading_days <= 0:
        return start_date
    current = start_date
    removed = 0
    while removed < trading_days:
        current -= timedelta(days=1)
        if current.weekday() < 5:
            removed += 1
    return current


# IST is the canonical market clock for all blackout-window date math.
IST = ZoneInfo("Asia/Kolkata")


def _extract_dividend_amount(text: str) -> float | None:
    """Extract per-share dividend amount from corporate event text.

    Delegates to the shared extractor so BSE scrapers and RiskGuard can never
    disagree on face-value vs. aggregate-payout vs. per-share parsing.
    """
    return _shared_dividend_amount(text, require_dividend_keyword=False)


# ── Data Containers ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class OrderGeometry:
    """Computed tick-aligned trigger and limit prices."""

    buy_trigger: float
    buy_limit: float
    sl_trigger: float
    sl_limit: float
    target_trigger: float
    target_limit: float
    tick_size: float
    buy_limit_buffer_pct: float = 0.0050   # +0.50%
    sl_limit_buffer_pct: float = 0.0150    # -1.50%
    target_limit_buffer_pct: float = 0.0020  # -0.20%


@dataclass(frozen=True)
class SizingResult:
    """Computed dual-cap position size and risk metrics."""

    quantity: int
    risk_cap_qty: int
    capital_cap_qty: int
    binding_constraint: str  # "CAPITAL_CAP" | "RISK_CAP"
    worst_case_risk_per_share: float
    worst_case_risk_inr: float
    worst_case_risk_pct: float
    capital_deployed_inr: float
    capital_deployed_pct: float
    reward_risk_ratio_worst: float
    reward_risk_ratio_trigger: float


@dataclass
class RiskValidationRequest:
    """Input payload submitted to RiskGuard for validation and sizing."""

    tradingsymbol: str
    stage: GTTStage
    cmp: float  # Current Market Price (LTP)
    atr: float  # Wilder 14-day ATR
    portfolio_capital: float
    available_cash: float
    lower_circuit_limit: float
    upper_circuit_limit: float
    isin: str | None = None
    sector: str | None = None
    buy_trigger: float | None = None
    target_trigger: float | None = None
    requested_sell_qty: int | None = None
    existing_holding_qty: int = 0
    existing_sector_value: float = 0.0
    pending_stock_commits: float = 0.0
    pending_sector_commits: float = 0.0
    total_pending_buy_cash: float = 0.0
    tick_size: float | None = None
    corporate_events: list[Any] = field(default_factory=list)
    custom_timestamp: float | None = None
    current_date: date | None = None
    sl_trigger: float | None = None


@dataclass
class RiskValidationResult:
    """Output validation verdict emitted by RiskGuard."""

    is_valid: bool
    rejection_reasons: list[RejectionReason]
    rejection_details: list[str]
    geometry: OrderGeometry | None = None
    sizing: SizingResult | None = None
    proposal_payload: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ── RiskGuard Engine ───────────────────────────────────────────────────────────


class RiskGuard:
    """Deterministic, zero-LLM risk guardrail and dual-cap position sizing validator."""

    def __init__(
        self,
        max_risk_pct: float = DEFAULT_MAX_RISK_PER_TRADE_PCT,
        max_position_pct: float = DEFAULT_MAX_POSITION_SIZE_PCT,
        max_sector_pct: float = DEFAULT_MAX_SECTOR_SIZE_PCT,
        duplicate_window_sec: int = DEFAULT_DUPLICATE_ORDER_WINDOW_SEC,
        ledger: SQLiteLedger | None = None,
    ) -> None:
        self.max_risk_pct = max_risk_pct
        self.max_position_pct = max_position_pct
        self.max_sector_pct = max_sector_pct
        self.duplicate_window_sec = duplicate_window_sec
        self.ledger = ledger
        self._recent_proposals: dict[tuple[str, str], float] = {}

    def reset_duplicate_history(self) -> None:
        """Clear recent proposal history (useful for unit testing)."""
        self._recent_proposals.clear()

    # ── Geometry and Sizing Math ───────────────────────────────────────────────

    def compute_geometry(
        self,
        buy_trigger: float,
        target_trigger: float,
        atr: float,
        tick_size: float,
        lower_circuit: float,
        upper_circuit: float,
        sl_trigger: float | None = None,
    ) -> OrderGeometry:
        """Compute tick-aligned trigger and limit prices with circuit clamping.

        Geometry Rules:
        - Buy Limit: +0.50% above Buy Trigger, rounded to tick.
        - SL Trigger: Explicit sl_trigger override or Buy Trigger - 2 * ATR, rounded to tick.
        - SL Limit: -1.50% below SL Trigger, rounded to tick, clamped >= lower_circuit.
        - Target Limit: -0.20% below Target Trigger, rounded to tick, clamped <= upper_circuit.
        """
        # 1. Buy limit (+0.50% buffer)
        raw_buy_limit = buy_trigger * 1.0050
        buy_limit = round_to_tick(raw_buy_limit, tick_size)

        # 2. SL trigger (explicit override or 2 * ATR dip stop)
        raw_sl_trigger = sl_trigger if sl_trigger is not None else buy_trigger - (2.0 * atr)
        resolved_sl_trigger = round_to_tick(raw_sl_trigger, tick_size)

        # 3. SL limit (-1.50% buffer, clamped >= lower_circuit using ceiling tick)
        raw_sl_limit = resolved_sl_trigger * 0.9850
        sl_limit = round_to_tick(raw_sl_limit, tick_size)
        if sl_limit < lower_circuit:
            sl_limit = round_to_tick(lower_circuit, tick_size, rounding=ROUND_CEILING)

        # 4. Target limit (-0.20% buffer, clamped <= upper_circuit using floor tick)
        raw_target_limit = target_trigger * 0.9980
        target_limit = round_to_tick(raw_target_limit, tick_size)
        if target_limit > upper_circuit:
            target_limit = round_to_tick(upper_circuit, tick_size, rounding=ROUND_FLOOR)

        return OrderGeometry(
            buy_trigger=round_to_tick(buy_trigger, tick_size),
            buy_limit=buy_limit,
            sl_trigger=resolved_sl_trigger,
            sl_limit=sl_limit,
            target_trigger=round_to_tick(target_trigger, tick_size),
            target_limit=target_limit,
            tick_size=tick_size,
        )

    def calculate_dual_cap_size(
        self,
        portfolio_capital: float,
        geometry: OrderGeometry,
        max_risk_pct: float | None = None,
        max_position_pct: float | None = None,
    ) -> SizingResult:
        """Calculate share count Q = min(Q_risk, Q_capital) against worst-case loss."""
        r_pct = max_risk_pct if max_risk_pct is not None else self.max_risk_pct
        c_pct = max_position_pct if max_position_pct is not None else self.max_position_pct

        max_risk_inr = portfolio_capital * r_pct
        max_capital_inr = portfolio_capital * c_pct

        if geometry.buy_limit <= 0:
            raise ValueError(
                f"Invalid buy limit: Buy limit ({geometry.buy_limit}) must be > 0"
            )

        worst_case_risk_per_share = round(geometry.buy_limit - geometry.sl_limit, 4)
        if worst_case_risk_per_share <= 0:
            raise ValueError(
                f"Invalid risk per share: Buy limit ({geometry.buy_limit}) <= SL limit ({geometry.sl_limit})"
            )

        q_risk = math.floor(max_risk_inr / worst_case_risk_per_share)
        q_capital = math.floor(max_capital_inr / geometry.buy_limit)

        quantity = min(q_risk, q_capital)
        binding_constraint = "CAPITAL_CAP" if q_capital <= q_risk else "RISK_CAP"

        worst_case_risk_inr = round(quantity * worst_case_risk_per_share, 2)
        worst_case_risk_pct = round(worst_case_risk_inr / portfolio_capital, 4) if portfolio_capital > 0 else 0.0

        capital_deployed_inr = round(quantity * geometry.buy_limit, 2)
        capital_deployed_pct = round(capital_deployed_inr / portfolio_capital, 4) if portfolio_capital > 0 else 0.0

        worst_reward_per_share = geometry.target_limit - geometry.buy_limit
        rr_worst = round(worst_reward_per_share / worst_case_risk_per_share, 2) if worst_case_risk_per_share > 0 else 0.0

        trigger_risk = geometry.buy_trigger - geometry.sl_trigger
        trigger_reward = geometry.target_trigger - geometry.buy_trigger
        rr_trigger = round(trigger_reward / trigger_risk, 2) if trigger_risk > 0 else 0.0

        return SizingResult(
            quantity=quantity,
            risk_cap_qty=q_risk,
            capital_cap_qty=q_capital,
            binding_constraint=binding_constraint,
            worst_case_risk_per_share=worst_case_risk_per_share,
            worst_case_risk_inr=worst_case_risk_inr,
            worst_case_risk_pct=worst_case_risk_pct,
            capital_deployed_inr=capital_deployed_inr,
            capital_deployed_pct=capital_deployed_pct,
            reward_risk_ratio_worst=rr_worst,
            reward_risk_ratio_trigger=rr_trigger,
        )

    # ── Guardrail Rules ────────────────────────────────────────────────────────

    def check_clause_1_6(self, trigger_price: float, cmp: float) -> tuple[bool, str | None]:
        """Verify Zerodha GTT Clause 1.6 minimum proximity distance.

        Rules:
        - If CMP >= ₹50.00: |trigger - cmp| / cmp >= 0.0025 (0.25%)
        - If CMP < ₹50.00: |trigger - cmp| >= ₹0.09
        - Trigger price cannot equal CMP, and both must be finite and positive.
        """
        if not _is_finite_number(cmp) or cmp <= 0.0:
            return False, f"CMP ({cmp}) must be finite and > 0 for Clause 1.6 check"
        if not _is_finite_number(trigger_price) or trigger_price <= 0.0:
            return False, f"Trigger price ({trigger_price}) must be finite and > 0 for Clause 1.6 check"

        diff = abs(trigger_price - cmp)
        if diff == 0.0:
            return False, f"Trigger price ({trigger_price}) cannot be exactly equal to CMP ({cmp})"

        if cmp >= 50.0:
            required = cmp * 0.0025
            if diff < (required - 1e-5):
                return (
                    False,
                    f"Clause 1.6 proximity violation: |trigger ({trigger_price}) - cmp ({cmp})| = {diff:.4f} "
                    f"is less than required 0.25% distance ({required:.4f})",
                )
        else:
            required = 0.09
            if diff < (required - 1e-5):
                return (
                    False,
                    f"Clause 1.6 proximity violation: |trigger ({trigger_price}) - cmp ({cmp})| = {diff:.2f} "
                    f"is less than required ₹0.09 distance ({required:.2f}) for sub-₹50 stock",
                )

        return True, None

    def check_circuit_limits(
        self,
        prices: Mapping[str, float],
        lower_circuit: float,
        upper_circuit: float,
    ) -> tuple[bool, list[str]]:
        """Verify that proposed prices stay strictly within circuit bands."""
        errors: list[str] = []
        for name, price in prices.items():
            if price < lower_circuit:
                errors.append(f"{name} ({price}) is below lower circuit limit ({lower_circuit})")
            if price > upper_circuit:
                errors.append(f"{name} ({price}) is above upper circuit limit ({upper_circuit})")
        return len(errors) == 0, errors

    def check_duplicate_suppression(
        self,
        tradingsymbol: str,
        stage: GTTStage,
        now_ts: float | None = None,
    ) -> tuple[bool, str | None]:
        """Suppress identical GTT orders placed within the 30-second window."""
        ts = now_ts if now_ts is not None else time.time()
        sym_upper = tradingsymbol.upper()
        key = (sym_upper, stage.value)
        last_ts = self._recent_proposals.get(key)

        if last_ts is not None:
            elapsed = ts - last_ts
            if 0.0 <= elapsed < self.duplicate_window_sec:
                return (
                    False,
                    f"Duplicate order suppressed for {tradingsymbol} ({stage.value}): "
                    f"{elapsed:.1f}s elapsed < {self.duplicate_window_sec}s window",
                )

        if self.ledger is not None and hasattr(self.ledger, "has_recent_gtt_proposal"):
            stage_int = 1 if stage == GTTStage.STAGE_1_BUY_DIP else 2
            # has_recent_gtt_proposal already consults BOTH gtt_proposals and
            # gtt_audit_log (excluding DELETE/REJECT rows) — no local fallback loop needed.
            now_iso = datetime.fromtimestamp(ts, tz=UTC).isoformat()
            try:
                try:
                    suppressed = self.ledger.has_recent_gtt_proposal(
                        sym_upper, stage_int, self.duplicate_window_sec, now_iso=now_iso
                    )
                except TypeError:
                    # Ledger implementations that predate the now_iso keyword.
                    suppressed = self.ledger.has_recent_gtt_proposal(
                        sym_upper, stage_int, self.duplicate_window_sec
                    )
            except Exception as e:
                # FAIL-CLOSED: unable to verify the dedup window, so suppress
                # rather than risk a duplicate GTT.
                logger.exception(
                    "dedup_ledger_check_failed",
                    symbol=sym_upper,
                    stage=stage.value,
                )
                return (
                    False,
                    f"Duplicate suppression failed closed for {tradingsymbol} ({stage.value}): "
                    f"ledger dedup check errored ({e})",
                )
            if suppressed:
                return (
                    False,
                    f"Duplicate order suppressed for {tradingsymbol} ({stage.value}) via ledger "
                    f"within {self.duplicate_window_sec}s window",
                )

        return True, None

    def record_proposal(
        self,
        tradingsymbol: str,
        stage: GTTStage,
        now_ts: float | None = None,
    ) -> None:
        """Record timestamp of a successfully validated proposal.

        Persists the proposal timestamp to the ledger's gtt_proposals table so
        duplicate suppression survives process restarts and multiple RiskGuard
        instances. NEVER called from validate_and_size's read-only paths.
        """
        ts = now_ts if now_ts is not None else time.time()
        sym_upper = tradingsymbol.upper()
        self._recent_proposals[(sym_upper, stage.value)] = ts

        if self.ledger is not None and hasattr(self.ledger, "record_gtt_proposal"):
            stage_int = 1 if stage == GTTStage.STAGE_1_BUY_DIP else 2
            now_iso = datetime.fromtimestamp(ts, tz=UTC).isoformat()
            try:
                self.ledger.record_gtt_proposal(sym_upper, stage_int, now_iso)
            except Exception:
                # In-memory _recent_proposals still guards this process; the
                # ledger write only extends suppression across restarts.
                logger.exception(
                    "record_gtt_proposal_ledger_failed",
                    symbol=sym_upper,
                    stage=stage.value,
                )

    def check_corporate_actions_blackout(
        self,
        events: Sequence[Mapping[str, Any] | Any],
        cmp: float,
        blackout_days: int = 5,
        current_date: date | None = None,
    ) -> tuple[bool, list[str]]:
        """Check for upcoming high-impact BSE corporate events causing GTT cancellation or shock.

        Blackout Triggers:
        - Board meetings scheduled within next 5 trading days (earnings/results).
        - Stock splits, bonus issues, rights issues, or amalgamations/mergers/demergers.
        - Extraordinary dividends exceeding 2.0% of market price.
        """
        if current_date is None:
            today = datetime.now(IST).date()
        elif isinstance(current_date, datetime):
            today = current_date.date()
        else:
            today = current_date

        cutoff_date = _add_trading_days(today, blackout_days)
        # BSE feeds carry filing dates (NEWS_DT); cap the backward grace to 5
        # trading days so stale filings (e.g. a results announcement filed 25
        # days ago) can never trigger a blackout.
        lookback_floor = _subtract_trading_days(today, 5)
        reasons: list[str] = []

        def _ev_get(ev_obj: Any, key: str, default: Any | None = None) -> Any:
            if isinstance(ev_obj, Mapping):
                return ev_obj.get(key, default)
            return getattr(ev_obj, key, default)

        for ev in events:
            # Parse event date (ex_date / event_date / date), checking datetime before date
            raw_date = _ev_get(ev, "ex_date") or _ev_get(ev, "event_date") or _ev_get(ev, "date")
            ev_date: date | None = None
            if isinstance(raw_date, datetime):
                ev_date = raw_date.date()
            elif isinstance(raw_date, date):
                ev_date = raw_date
            elif isinstance(raw_date, str):
                raw_str = raw_date.strip()
                if raw_str:
                    try:
                        ev_date = datetime.fromisoformat(raw_str).date()
                    except ValueError:
                        date_part = raw_str.split()[0]
                        for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y"):
                            try:
                                ev_date = datetime.strptime(date_part, fmt).date()
                                break
                            except ValueError:
                                continue

            # Ignore events dated beyond the forward blackout window or older
            # than the 5-trading-day filing grace. Events whose date may be a
            # future ex_date inside the forward window get full treatment.
            if ev_date is not None and (ev_date < lookback_floor or ev_date > cutoff_date):
                continue

            category = str(_ev_get(ev, "category") or _ev_get(ev, "event_type") or "").lower()
            title_raw = str(_ev_get(ev, "title") or "")
            desc_raw = str(_ev_get(ev, "description") or "")
            title = title_raw.lower()
            desc = desc_raw.lower()
            text = f"{category} {title} {desc}"

            # 1. Earnings / Board Meeting check
            if "board meeting" in text or "board_meeting" in category:
                if any(w in text for w in ("result", "financial", "earnings", "dividend", "quarter")):
                    reasons.append(
                        f"Corporate Action Blackout: Board meeting scheduled on {ev_date or 'upcoming'} ({title})"
                    )

            # 2. Stock Splits
            if "split" in text or "sub-division" in text or "subdivision" in text:
                reasons.append(
                    f"Corporate Action Blackout: Stock split / sub-division announcement ({title})"
                )

            # 3. Bonus Issue
            if "bonus" in text:
                reasons.append(f"Corporate Action Blackout: Bonus issue announcement ({title})")

            # 4. Rights Issue
            if "rights" in text and "issue" in text:
                reasons.append(f"Corporate Action Blackout: Rights issue announcement ({title})")

            # 5. Amalgamation / Merger / Demerger
            if any(w in text for w in ("amalgamation", "merger", "demerger")):
                reasons.append(
                    f"Corporate Action Blackout: Amalgamation/merger/demerger announcement ({title})"
                )

            # 6. Extraordinary Dividend > 2% of CMP
            if "dividend" in text:
                div_amount = _ev_get(ev, "dividend_amount")
                if div_amount is None:
                    div_amount = _extract_dividend_amount(f"{title_raw} {desc_raw}")
                if div_amount is not None and not isinstance(div_amount, bool):
                    try:
                        div_amt = float(div_amount)
                        if (
                            _is_finite_number(cmp)
                            and cmp > 0
                            and math.isfinite(div_amt)
                            and (div_amt / cmp) > 0.02
                        ):
                            reasons.append(
                                f"Corporate Action Blackout: Dividend of ₹{div_amt} exceeds 2% of CMP ₹{cmp}"
                            )
                    except (ValueError, TypeError):
                        pass

        return len(reasons) == 0, reasons

    # ── Main Validation Entry Point ────────────────────────────────────────────

    def validate_and_size(self, request: RiskValidationRequest) -> RiskValidationResult:
        """Execute complete deterministic validation and position sizing pipeline."""
        rejection_reasons: list[RejectionReason] = []
        rejection_details: list[str] = []
        diagnostics: dict[str, Any] = {}

        # 1. Resolve and validate Tick Size
        tick: float
        if request.tick_size is not None:
            canonical_tick: float | None = None
            if _is_finite_number(request.tick_size) and float(request.tick_size) > 0.0:
                raw_tick = float(request.tick_size)
                canonical_tick = next(
                    (t for t in VALID_NSE_TICK_SIZES if abs(raw_tick - t) <= 1e-9),
                    None,
                )
            if canonical_tick is None:
                diagnostics["tick_size"] = request.tick_size
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.INVALID_TICK_SIZE,
                    f"Invalid NSE tick_size ({request.tick_size!r}): must be a finite positive "
                    f"value in {sorted(VALID_NSE_TICK_SIZES)}",
                )
                return RiskValidationResult(
                    is_valid=False,
                    rejection_reasons=rejection_reasons,
                    rejection_details=rejection_details,
                    diagnostics=diagnostics,
                )
            tick = canonical_tick
        else:
            if _is_finite_number(request.cmp) and request.cmp > 0.0:
                tick = get_nse_dynamic_tick_size(float(request.cmp))
            else:
                tick = 0.01
        diagnostics["tick_size"] = tick

        # 2. 30-Second Duplicate Suppression Check
        dup_ok, dup_err = self.check_duplicate_suppression(
            request.tradingsymbol, request.stage, request.custom_timestamp
        )
        if not dup_ok and dup_err:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.DUPLICATE_ORDER_SUPPRESSED,
                dup_err,
            )

        # 3. BSE Corporate Action Blackout Check
        if request.corporate_events:
            corp_ok, corp_errs = self.check_corporate_actions_blackout(
                request.corporate_events,
                request.cmp,
                current_date=request.current_date,
            )
            if not corp_ok:
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.CORPORATE_ACTION_BLACKOUT,
                )
                rejection_details.extend(corp_errs)

        # 4. Stage-specific logic
        if request.stage == GTTStage.STAGE_2_SELL_OCO:
            return self._validate_stage_2_sell(request, tick, rejection_reasons, rejection_details, diagnostics)
        else:
            return self._validate_stage_1_buy(request, tick, rejection_reasons, rejection_details, diagnostics)

    def _validate_stage_1_buy(
        self,
        request: RiskValidationRequest,
        tick: float,
        rejection_reasons: list[RejectionReason],
        rejection_details: list[str],
        diagnostics: dict[str, Any],
    ) -> RiskValidationResult:
        """Validate Stage 1 Single-Leg Buy GTT proposal and compute dual-cap size."""
        if request.buy_trigger is None:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                "Stage 1 Buy proposal requires buy_trigger",
            )
            return RiskValidationResult(
                is_valid=False,
                rejection_reasons=rejection_reasons,
                rejection_details=rejection_details,
                diagnostics=diagnostics,
            )

        # Validate finite positive numeric inputs before Decimal geometry math
        pre_geom_errors: list[str] = []
        if not _is_finite_number(request.cmp) or request.cmp <= 0.0:
            pre_geom_errors.append(f"CMP ({request.cmp!r}) must be finite and > 0")
        if not _is_finite_number(request.atr) or request.atr <= 0.0:
            pre_geom_errors.append(f"ATR ({request.atr!r}) must be finite and > 0")
        if not _is_finite_number(request.buy_trigger) or request.buy_trigger <= 0.0:
            pre_geom_errors.append(f"buy_trigger ({request.buy_trigger!r}) must be finite and > 0")
        if request.sl_trigger is not None and (
            not _is_finite_number(request.sl_trigger) or request.sl_trigger <= 0.0
        ):
            pre_geom_errors.append(f"sl_trigger ({request.sl_trigger!r}) must be finite and > 0")
        if (
            not _is_finite_number(request.lower_circuit_limit)
            or not _is_finite_number(request.upper_circuit_limit)
            or request.lower_circuit_limit <= 0.0
            or request.upper_circuit_limit <= 0.0
            or request.lower_circuit_limit >= request.upper_circuit_limit
        ):
            pre_geom_errors.append(
                f"Invalid circuit limits: lower ({request.lower_circuit_limit!r}) and "
                f"upper ({request.upper_circuit_limit!r}) must be finite positive with lower < upper"
            )

        # Target trigger fallback if not specified: default 2.5R trigger target
        target_trigger = request.target_trigger
        if (
            target_trigger is None
            and _is_finite_number(request.buy_trigger)
            and _is_finite_number(request.atr)
        ):
            target_trigger = request.buy_trigger + (2.5 * 2.0 * request.atr)

        if target_trigger is None or not _is_finite_number(target_trigger) or target_trigger <= 0.0:
            pre_geom_errors.append(
                f"target_trigger ({target_trigger!r}) must be finite and > 0"
            )

        if pre_geom_errors:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
            )
            rejection_details.extend(pre_geom_errors)
            return RiskValidationResult(
                is_valid=False,
                rejection_reasons=rejection_reasons,
                rejection_details=rejection_details,
                diagnostics=diagnostics,
            )

        assert target_trigger is not None
        if target_trigger <= request.buy_trigger:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                f"target_trigger ({target_trigger}) must be strictly > buy_trigger ({request.buy_trigger})",
            )

        # Validate finiteness & non-negativity (and non-bool) for capital, cash, and exposure fields
        capital_valid = _is_finite_number(request.portfolio_capital) and request.portfolio_capital >= 0.0
        if not capital_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CAPITAL_CAP_EXCEEDED,
                f"portfolio_capital ({request.portfolio_capital!r}) must be finite and >= 0",
            )

        cash_valid = _is_finite_number(request.available_cash) and request.available_cash >= 0.0
        if not cash_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INSUFFICIENT_CASH_PENDING_GTT,
                f"available_cash ({request.available_cash!r}) must be finite and >= 0",
            )

        pending_cash_valid = (
            _is_finite_number(request.total_pending_buy_cash)
            and request.total_pending_buy_cash >= 0.0
        )
        if not pending_cash_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INSUFFICIENT_CASH_PENDING_GTT,
                f"total_pending_buy_cash ({request.total_pending_buy_cash!r}) must be finite and >= 0",
            )

        holding_valid = (
            _is_finite_number(request.existing_holding_qty)
            and request.existing_holding_qty >= 0
        )
        if not holding_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CAPITAL_CAP_EXCEEDED,
                f"existing_holding_qty ({request.existing_holding_qty!r}) must be finite and >= 0",
            )

        pending_stock_valid = (
            _is_finite_number(request.pending_stock_commits)
            and request.pending_stock_commits >= 0.0
        )
        if not pending_stock_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CAPITAL_CAP_EXCEEDED,
                f"pending_stock_commits ({request.pending_stock_commits!r}) must be finite and >= 0",
            )

        sector_val_valid = (
            _is_finite_number(request.existing_sector_value)
            and request.existing_sector_value >= 0.0
        )
        if not sector_val_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.SECTOR_CAP_EXCEEDED,
                f"existing_sector_value ({request.existing_sector_value!r}) must be finite and >= 0",
            )

        pending_sector_valid = (
            _is_finite_number(request.pending_sector_commits)
            and request.pending_sector_commits >= 0.0
        )
        if not pending_sector_valid:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.SECTOR_CAP_EXCEEDED,
                f"pending_sector_commits ({request.pending_sector_commits!r}) must be finite and >= 0",
            )

        # Compute full Order Geometry
        geometry = self.compute_geometry(
            buy_trigger=request.buy_trigger,
            target_trigger=target_trigger,
            atr=request.atr,
            tick_size=tick,
            lower_circuit=request.lower_circuit_limit,
            upper_circuit=request.upper_circuit_limit,
            sl_trigger=request.sl_trigger,
        )

        # Clause 1.6 Proximity Check on tick-rounded Buy Trigger vs CMP
        c16_ok, c16_err = self.check_clause_1_6(geometry.buy_trigger, request.cmp)
        if not c16_ok and c16_err:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CLAUSE_1_6_PROXIMITY_VIOLATION,
                c16_err,
            )

        # Verify Tick Alignment
        for name, val in [
            ("buy_trigger", geometry.buy_trigger),
            ("buy_limit", geometry.buy_limit),
            ("sl_trigger", geometry.sl_trigger),
            ("sl_limit", geometry.sl_limit),
            ("target_trigger", geometry.target_trigger),
            ("target_limit", geometry.target_limit),
        ]:
            if not is_tick_aligned(val, tick):
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.INVALID_TICK_SIZE,
                    f"{name} ({val}) is not aligned to tick size {tick}",
                )

        # Circuit Limits Check across all 6 geometry prices
        circ_ok, circ_errs = self.check_circuit_limits(
            {
                "buy_trigger": geometry.buy_trigger,
                "buy_limit": geometry.buy_limit,
                "sl_trigger": geometry.sl_trigger,
                "sl_limit": geometry.sl_limit,
                "target_trigger": geometry.target_trigger,
                "target_limit": geometry.target_limit,
            },
            request.lower_circuit_limit,
            request.upper_circuit_limit,
        )
        if not circ_ok:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CIRCUIT_LIMIT_BREACH,
            )
            rejection_details.extend(circ_errs)

        # Post-clamp & post-rounding price geometry bounds checks
        if geometry.sl_limit <= 0.0 or geometry.sl_limit > geometry.sl_trigger:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                f"Invalid SL geometry after circuit clamp: sl_limit ({geometry.sl_limit}) "
                f"must be > 0 and <= sl_trigger ({geometry.sl_trigger})",
            )
        if geometry.sl_trigger >= geometry.buy_trigger:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                f"Invalid Stage 1 SL/Buy geometry: sl_trigger ({geometry.sl_trigger}) "
                f"must be strictly < buy_trigger ({geometry.buy_trigger})",
            )
        if geometry.buy_limit < geometry.buy_trigger or geometry.target_limit > geometry.target_trigger:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                "Invalid limit/trigger geometry: expected buy_limit >= buy_trigger "
                "and target_limit <= target_trigger",
            )
        if geometry.buy_trigger >= geometry.target_trigger:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                f"Invalid Stage 1 target geometry: target_trigger ({geometry.target_trigger}) "
                f"must be strictly > buy_trigger ({geometry.buy_trigger})",
            )
        if geometry.buy_limit >= geometry.target_limit:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                f"Invalid Stage 1 reward-to-risk geometry: target_limit ({geometry.target_limit}) "
                f"must be strictly > buy_limit ({geometry.buy_limit})",
            )

        # Sizing Calculation
        sizing: SizingResult | None = None
        if capital_valid:
            try:
                sizing = self.calculate_dual_cap_size(
                    portfolio_capital=request.portfolio_capital,
                    geometry=geometry,
                )
            except Exception as e:
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.INVALID_PRICE_GEOMETRY,
                    f"Sizing calculation failed: {e}",
                )

        if sizing is not None:
            diagnostics["sizing"] = sizing
            if sizing.quantity <= 0:
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.ZERO_QUANTITY_SIZED,
                    f"Sized quantity is 0 (risk_cap_qty={sizing.risk_cap_qty}, capital_cap_qty={sizing.capital_cap_qty})",
                )

            # Optional SQLiteLedger fallbacks for pending buy cash, stock & sector commits (read-only)
            effective_pending_buy_cash = request.total_pending_buy_cash
            effective_pending_stock = request.pending_stock_commits
            effective_pending_sector = request.pending_sector_commits
            if self.ledger is not None:
                if pending_cash_valid and effective_pending_buy_cash == 0.0 and hasattr(
                    self.ledger, "get_total_pending_buy_cash"
                ):
                    try:
                        effective_pending_buy_cash = float(self.ledger.get_total_pending_buy_cash())
                    except Exception as e:
                        # FAIL-CLOSED: a ledger read error must never silently
                        # zero out pending-GTT cash reservations on a wired DB.
                        logger.exception("ledger_pending_cash_read_failed")
                        pending_cash_valid = False
                        _add_rejection(
                            rejection_reasons,
                            rejection_details,
                            RejectionReason.INSUFFICIENT_CASH_PENDING_GTT,
                            f"Ledger read of pending GTT cash commitment failed; failing closed ({e})",
                        )
                    else:
                        if not _is_finite_number(effective_pending_buy_cash) or effective_pending_buy_cash < 0.0:
                            pending_cash_valid = False
                            _add_rejection(
                                rejection_reasons,
                                rejection_details,
                                RejectionReason.INSUFFICIENT_CASH_PENDING_GTT,
                                f"Ledger total_pending_buy_cash ({effective_pending_buy_cash!r}) must be finite and >= 0",
                            )
                need_stock_ledger = (
                    pending_stock_valid
                    and effective_pending_stock == 0.0
                    and hasattr(self.ledger, "get_pending_buy_commits")
                )
                req_sector_clean = (
                    request.sector.strip().lower()
                    if isinstance(request.sector, str) and request.sector.strip()
                    else ""
                )
                need_sector_ledger = (
                    pending_sector_valid
                    and effective_pending_sector == 0.0
                    and bool(req_sector_clean)
                    and hasattr(self.ledger, "get_pending_buy_commits")
                )
                if need_stock_ledger or need_sector_ledger:
                    try:
                        commits = self.ledger.get_pending_buy_commits()
                    except Exception as e:
                        # FAIL-CLOSED: a ledger read error must never silently
                        # bypass the 10% single-stock or 25% sector concentration cap.
                        logger.exception("ledger_pending_commits_read_failed")
                        if need_stock_ledger:
                            pending_stock_valid = False
                            _add_rejection(
                                rejection_reasons,
                                rejection_details,
                                RejectionReason.CAPITAL_CAP_EXCEEDED,
                                f"Ledger read of pending stock commits failed; failing closed ({e})",
                            )
                        if need_sector_ledger:
                            pending_sector_valid = False
                            _add_rejection(
                                rejection_reasons,
                                rejection_details,
                                RejectionReason.SECTOR_CAP_EXCEEDED,
                                f"Ledger read of pending sector commits failed; failing closed ({e})",
                            )
                    else:
                        if need_stock_ledger:
                            sym_upper = request.tradingsymbol.upper()
                            try:
                                effective_pending_stock = sum(
                                    float(c.get("allocated_cash", 0.0))
                                    for c in commits
                                    if str(c.get("tradingsymbol", "")).upper() == sym_upper
                                )
                            except (TypeError, ValueError) as e:
                                pending_stock_valid = False
                                _add_rejection(
                                    rejection_reasons,
                                    rejection_details,
                                    RejectionReason.CAPITAL_CAP_EXCEEDED,
                                    f"Ledger pending_stock_commits invalid ({e})",
                                )
                            else:
                                if not _is_finite_number(effective_pending_stock) or effective_pending_stock < 0.0:
                                    pending_stock_valid = False
                                    _add_rejection(
                                        rejection_reasons,
                                        rejection_details,
                                        RejectionReason.CAPITAL_CAP_EXCEEDED,
                                        f"Ledger pending_stock_commits ({effective_pending_stock!r}) must be finite and >= 0",
                                    )
                        if need_sector_ledger:
                            try:
                                effective_pending_sector = sum(
                                    float(c.get("allocated_cash", 0.0))
                                    for c in commits
                                    if str(c.get("sector") or "").strip().lower() == req_sector_clean
                                )
                            except (TypeError, ValueError) as e:
                                pending_sector_valid = False
                                _add_rejection(
                                    rejection_reasons,
                                    rejection_details,
                                    RejectionReason.SECTOR_CAP_EXCEEDED,
                                    f"Ledger pending_sector_commits invalid ({e})",
                                )
                            else:
                                if not _is_finite_number(effective_pending_sector) or effective_pending_sector < 0.0:
                                    pending_sector_valid = False
                                    _add_rejection(
                                        rejection_reasons,
                                        rejection_details,
                                        RejectionReason.SECTOR_CAP_EXCEEDED,
                                        f"Ledger pending_sector_commits ({effective_pending_sector!r}) must be finite and >= 0",
                                    )

            # Concentration Caps Verification
            new_order_val = sizing.capital_deployed_inr

            # 1. Single-stock 10% concentration cap
            if capital_valid and holding_valid and pending_stock_valid:
                total_stock_exposure = (
                    (request.existing_holding_qty * request.cmp)
                    + effective_pending_stock
                    + new_order_val
                )
                max_stock_val = request.portfolio_capital * self.max_position_pct
                if total_stock_exposure > (max_stock_val + 1.0):  # +1.0 rupee rounding tolerance
                    _add_rejection(
                        rejection_reasons,
                        rejection_details,
                        RejectionReason.CAPITAL_CAP_EXCEEDED,
                        f"Single-stock 10% cap exceeded: total exposure ₹{total_stock_exposure:.2f} "
                        f"> limit ₹{max_stock_val:.2f}",
                    )

            # 2. Sector 25% concentration cap
            if capital_valid and sector_val_valid and pending_sector_valid:
                total_sector_exposure = (
                    request.existing_sector_value
                    + effective_pending_sector
                    + new_order_val
                )
                max_sector_val = request.portfolio_capital * self.max_sector_pct
                if total_sector_exposure > (max_sector_val + 1.0):
                    _add_rejection(
                        rejection_reasons,
                        rejection_details,
                        RejectionReason.SECTOR_CAP_EXCEEDED,
                        f"Sector 25% cap exceeded: total exposure ₹{total_sector_exposure:.2f} "
                        f"> limit ₹{max_sector_val:.2f}",
                    )

            # 3. Pending-GTT Cash Reservation Check
            if cash_valid and pending_cash_valid:
                total_cash_needed = effective_pending_buy_cash + new_order_val
                if total_cash_needed > request.available_cash:
                    _add_rejection(
                        rejection_reasons,
                        rejection_details,
                        RejectionReason.INSUFFICIENT_CASH_PENDING_GTT,
                        f"Pending GTT cash commitment exceeded: total committed ₹{total_cash_needed:.2f} "
                        f"> available cash ₹{request.available_cash:.2f}",
                    )

        is_valid = len(rejection_reasons) == 0

        proposal_payload: dict[str, Any] | None = None
        if is_valid and sizing is not None:
            self.record_proposal(request.tradingsymbol, request.stage, request.custom_timestamp)
            proposal_payload = {
                "type": "single",
                "condition": {
                    "exchange": "NSE",
                    "tradingsymbol": request.tradingsymbol.upper(),
                    "trigger_values": [geometry.buy_trigger],
                    "last_price": request.cmp,
                },
                "orders": [
                    {
                        "exchange": "NSE",
                        "tradingsymbol": request.tradingsymbol.upper(),
                        "transaction_type": "BUY",
                        "quantity": sizing.quantity,
                        "order_type": "LIMIT",
                        "product": "CNC",
                        "price": geometry.buy_limit,
                    }
                ],
                "stage": request.stage.value,
                "worst_case_risk_inr": sizing.worst_case_risk_inr,
                "capital_deployed_inr": sizing.capital_deployed_inr,
            }

        return RiskValidationResult(
            is_valid=is_valid,
            rejection_reasons=rejection_reasons,
            rejection_details=rejection_details,
            geometry=geometry,
            sizing=sizing,
            proposal_payload=proposal_payload,
            diagnostics=diagnostics,
        )

    def _validate_stage_2_sell(
        self,
        request: RiskValidationRequest,
        tick: float,
        rejection_reasons: list[RejectionReason],
        rejection_details: list[str],
        diagnostics: dict[str, Any],
    ) -> RiskValidationResult:
        """Validate Stage 2 Two-Leg Sell OCO Stop-Loss + Target proposal."""
        raw_sell_qty = request.requested_sell_qty
        sell_qty_valid = True
        sell_qty = 0
        if raw_sell_qty is None:
            sell_qty_valid = False
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.ZERO_QUANTITY_SIZED,
                "requested_sell_qty (None) must be > 0 for Stage 2 Sell OCO",
            )
        elif (
            not _is_finite_number(raw_sell_qty)
            or raw_sell_qty <= 0
            or int(raw_sell_qty) != raw_sell_qty
        ):
            sell_qty_valid = False
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.ZERO_QUANTITY_SIZED,
                f"requested_sell_qty ({raw_sell_qty!r}) must be a positive integer for Stage 2 Sell OCO",
            )
        else:
            sell_qty = int(raw_sell_qty)

        raw_holding_qty = request.existing_holding_qty
        holding_valid = True
        holding_qty = 0
        if (
            not _is_finite_number(raw_holding_qty)
            or raw_holding_qty < 0
            or int(raw_holding_qty) != raw_holding_qty
        ):
            holding_valid = False
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.STAGE_2_INSUFFICIENT_HOLDINGS,
                f"existing_holding_qty ({raw_holding_qty!r}) must be a non-negative integer for Stage 2 Sell OCO",
            )
        else:
            holding_qty = int(raw_holding_qty)

        # Strict Holdings Verification: holdings must exist and be >= sell_qty
        if sell_qty_valid and holding_valid and holding_qty < sell_qty:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.STAGE_2_INSUFFICIENT_HOLDINGS,
                f"Stage 2 CNC holding check failed: live holding ({holding_qty}) "
                f"< requested sell quantity ({sell_qty})",
            )

        # Validate finite positive numeric inputs before geometry math
        pre_geom_errors: list[str] = []
        if not _is_finite_number(request.cmp) or request.cmp <= 0.0:
            pre_geom_errors.append(f"CMP ({request.cmp!r}) must be finite and > 0")
        if not _is_finite_number(request.atr) or request.atr <= 0.0:
            pre_geom_errors.append(f"ATR ({request.atr!r}) must be finite and > 0")
        if (
            not _is_finite_number(request.lower_circuit_limit)
            or not _is_finite_number(request.upper_circuit_limit)
            or request.lower_circuit_limit <= 0.0
            or request.upper_circuit_limit <= 0.0
            or request.lower_circuit_limit >= request.upper_circuit_limit
        ):
            pre_geom_errors.append(
                f"Invalid circuit limits: lower ({request.lower_circuit_limit!r}) and "
                f"upper ({request.upper_circuit_limit!r}) must be finite positive with lower < upper"
            )

        if request.buy_trigger is not None:
            if not _is_finite_number(request.buy_trigger) or request.buy_trigger <= 0.0:
                pre_geom_errors.append(f"buy_trigger ({request.buy_trigger!r}) must be finite and > 0")
            buy_entry = request.buy_trigger
        else:
            buy_entry = request.cmp

        if request.sl_trigger is not None and (
            not _is_finite_number(request.sl_trigger) or request.sl_trigger <= 0.0
        ):
            pre_geom_errors.append(f"sl_trigger ({request.sl_trigger!r}) must be finite and > 0")

        if request.target_trigger is not None:
            if not _is_finite_number(request.target_trigger) or request.target_trigger <= 0.0:
                pre_geom_errors.append(
                    f"target_trigger ({request.target_trigger!r}) must be finite and > 0"
                )
            target_trigger = request.target_trigger
        else:
            target_trigger = (
                buy_entry + (2.5 * 2.0 * request.atr)
                if _is_finite_number(buy_entry) and _is_finite_number(request.atr)
                else 0.0
            )
            if not _is_finite_number(target_trigger) or target_trigger <= 0.0:
                pre_geom_errors.append(
                    f"Derived target_trigger ({target_trigger!r}) must be finite and > 0"
                )

        if pre_geom_errors:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
            )
            rejection_details.extend(pre_geom_errors)
            return RiskValidationResult(
                is_valid=False,
                rejection_reasons=rejection_reasons,
                rejection_details=rejection_details,
                sizing=None,
                diagnostics=diagnostics,
            )

        geometry = self.compute_geometry(
            buy_trigger=buy_entry,
            target_trigger=target_trigger,
            atr=request.atr,
            tick_size=tick,
            lower_circuit=request.lower_circuit_limit,
            upper_circuit=request.upper_circuit_limit,
            sl_trigger=request.sl_trigger,
        )

        # Verify Tick Alignment on all Stage-2 legs
        for name, val in [
            ("sl_trigger", geometry.sl_trigger),
            ("sl_limit", geometry.sl_limit),
            ("target_trigger", geometry.target_trigger),
            ("target_limit", geometry.target_limit),
        ]:
            if not is_tick_aligned(val, tick):
                _add_rejection(
                    rejection_reasons,
                    rejection_details,
                    RejectionReason.INVALID_TICK_SIZE,
                    f"{name} ({val}) is not aligned to tick size {tick}",
                )

        # Strict Stage-2 OCO ordering bounds
        if not (
            0.0 < geometry.sl_limit <= geometry.sl_trigger < request.cmp
            < geometry.target_limit <= geometry.target_trigger
        ):
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.INVALID_PRICE_GEOMETRY,
                "Stage 2 Sell OCO bounds violated: expected 0 < "
                f"sl_limit ({geometry.sl_limit}) <= sl_trigger ({geometry.sl_trigger}) < "
                f"cmp ({request.cmp}) < target_limit ({geometry.target_limit}) <= "
                f"target_trigger ({geometry.target_trigger})",
            )

        # Verify Clause 1.6 on both legs vs CMP
        c16_sl_ok, c16_sl_err = self.check_clause_1_6(geometry.sl_trigger, request.cmp)
        if not c16_sl_ok and c16_sl_err:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CLAUSE_1_6_PROXIMITY_VIOLATION,
                f"SL leg: {c16_sl_err}",
            )

        c16_tgt_ok, c16_tgt_err = self.check_clause_1_6(geometry.target_trigger, request.cmp)
        if not c16_tgt_ok and c16_tgt_err:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CLAUSE_1_6_PROXIMITY_VIOLATION,
                f"Target leg: {c16_tgt_err}",
            )

        # Circuit limit checks
        circ_ok, circ_errs = self.check_circuit_limits(
            {
                "sl_trigger": geometry.sl_trigger,
                "sl_limit": geometry.sl_limit,
                "target_trigger": geometry.target_trigger,
                "target_limit": geometry.target_limit,
            },
            request.lower_circuit_limit,
            request.upper_circuit_limit,
        )
        if not circ_ok:
            _add_rejection(
                rejection_reasons,
                rejection_details,
                RejectionReason.CIRCUIT_LIMIT_BREACH,
            )
            rejection_details.extend(circ_errs)

        is_valid = len(rejection_reasons) == 0

        proposal_payload: dict[str, Any] | None = None
        if is_valid:
            self.record_proposal(request.tradingsymbol, request.stage, request.custom_timestamp)
            proposal_payload = {
                "type": "two-leg",
                "condition": {
                    "exchange": "NSE",
                    "tradingsymbol": request.tradingsymbol.upper(),
                    "trigger_values": [geometry.sl_trigger, geometry.target_trigger],
                    "last_price": request.cmp,
                },
                "orders": [
                    {
                        "exchange": "NSE",
                        "tradingsymbol": request.tradingsymbol.upper(),
                        "transaction_type": "SELL",
                        "quantity": sell_qty,
                        "order_type": "LIMIT",
                        "product": "CNC",
                        "price": geometry.sl_limit,
                    },
                    {
                        "exchange": "NSE",
                        "tradingsymbol": request.tradingsymbol.upper(),
                        "transaction_type": "SELL",
                        "quantity": sell_qty,
                        "order_type": "LIMIT",
                        "product": "CNC",
                        "price": geometry.target_limit,
                    },
                ],
                "stage": request.stage.value,
            }

        return RiskValidationResult(
            is_valid=is_valid,
            rejection_reasons=rejection_reasons,
            rejection_details=rejection_details,
            geometry=geometry,
            sizing=None,
            proposal_payload=proposal_payload,
            diagnostics=diagnostics,
        )
