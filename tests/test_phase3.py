"""Exhaustive pytest suite for Phase 3: Deterministic RiskGuard & Position Sizing Engine.

Covers:
1. Dynamic NSE tick-size table and tick rounding (NSE/CMTR/67133).
2. Zerodha Clause 1.6 minimum trigger distance (>=0.25% for >=₹50, >=₹0.09 for <₹50).
3. Circuit limit clamping and breach detection.
4. Worked Case A: ₹10L large-cap (68 sh, ₹0.10 tick, capital-cap binds at 9.98% / 0.63% risk).
5. Worked Case B: ₹10L mid-cap (158 sh, ₹0.05 tick, risk-cap binds at 9.53% / 1.00% risk).
6. 10% Single-stock concentration limit breach.
7. 25% Sector concentration limit breach.
8. Pending-GTT cash commitment reservation check (and SQLiteLedger integration).
9. 30-Second duplicate order suppression window.
10. BSE Corporate-action blackout (board meeting within 5 days, split, bonus, dividend > 2%).
11. Strict Stage-2 CNC holdings verification (quantity >= requested_sell_qty).
12. Zero quantity sized and invalid geometry rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from src.risk.risk_guard import (
    GTTStage,
    RejectionReason,
    RiskGuard,
    RiskValidationRequest,
    RiskValidationResult,
    get_nse_dynamic_tick_size,
    is_tick_aligned,
    round_to_tick,
)
from src.storage.ledger import SQLiteLedger

# ── 1. Dynamic NSE Tick Sizing & Precision Rounding ───────────────────────────


class TestNSETickSizing:
    """Verify NSE dynamic tick bands and precision rounding per Circular NSE/CMTR/67133."""

    @pytest.mark.parametrize(
        "price, expected_tick",
        [
            (50.0, 0.01),
            (249.99, 0.01),
            (250.0, 0.05),
            (640.0, 0.05),
            (1000.0, 0.05),
            (1000.01, 0.10),
            (1550.0, 0.10),
            (5000.0, 0.10),
            (5000.01, 0.50),
            (8500.0, 0.50),
            (10000.0, 0.50),
            (10000.01, 1.00),
            (18500.0, 1.00),
            (20000.0, 1.00),
            (20000.01, 5.00),
            (35000.0, 5.00),
        ],
    )
    def test_nse_dynamic_tick_bands(self, price: float, expected_tick: float) -> None:
        """Verify dynamic tick resolution matches regulatory price brackets."""
        assert get_nse_dynamic_tick_size(price) == expected_tick

    def test_round_to_tick_precision(self) -> None:
        """Verify rounding to tick avoids floating-point binary artifacts."""
        # 0.10 tick
        assert round_to_tick(1467.30000001, 0.10) == 1467.30
        assert round_to_tick(1375.06, 0.10) == 1375.10
        assert round_to_tick(1616.76, 0.10) == 1616.80

        # 0.05 tick
        assert round_to_tick(603.00, 0.05) == 603.00
        assert round_to_tick(539.78, 0.05) == 539.80
        assert round_to_tick(728.54, 0.05) == 728.55

        # 0.01 tick
        assert round_to_tick(123.456, 0.01) == 123.46

        # 0.50 tick
        assert round_to_tick(6500.22, 0.50) == 6500.00
        assert round_to_tick(6500.26, 0.50) == 6500.50

        # 1.00 & 5.00 tick
        assert round_to_tick(12345.6, 1.00) == 12346.00
        assert round_to_tick(25112.3, 5.00) == 25110.00
        assert round_to_tick(25113.8, 5.00) == 25115.00

    def test_is_tick_aligned(self) -> None:
        """Verify alignment checker detects invalid off-tick prices."""
        assert is_tick_aligned(1375.10, 0.10) is True
        assert is_tick_aligned(1375.05, 0.10) is False  # Off-tick for ₹0.10 band!
        assert is_tick_aligned(603.05, 0.05) is True
        assert is_tick_aligned(603.02, 0.05) is False
        assert is_tick_aligned(10.12346, 1e-5) is True
        assert is_tick_aligned(10.123456, 1e-5) is False
        assert is_tick_aligned(float("nan"), 0.05) is False
        assert is_tick_aligned(100.0, 0.0) is False
        assert is_tick_aligned(100.0, -0.05) is False

    def test_round_to_tick_scientific_notation_integer_and_invalid_tick(self) -> None:
        """Verify scientific-notation ticks (1e-5), integer ticks, and non-positive/non-finite guards."""
        assert round_to_tick(10.123456, 1e-5) == 10.12346
        assert round_to_tick(10.123454, 1e-5) == 10.12345
        assert round_to_tick(1234.6, 1.0) == 1235.0
        assert round_to_tick(24.0, 10.0) == 20.0
        assert round_to_tick(26.0, 10.0) == 30.0

        with pytest.raises(ValueError, match="tick_size"):
            round_to_tick(100.0, 0.0)
        with pytest.raises(ValueError, match="tick_size"):
            round_to_tick(100.0, -0.05)
        with pytest.raises(ValueError, match="tick_size"):
            round_to_tick(100.0, float("nan"))
        with pytest.raises(ValueError, match="price"):
            round_to_tick(float("inf"), 0.05)


# ── 2. Zerodha Clause 1.6 Proximity Validation ─────────────────────────────────


class TestClause16Proximity:
    """Verify minimum trigger distance rule from live CMP (Clause 1.6)."""

    def test_stocks_above_50_rupees(self) -> None:
        """Stocks >= ₹50 require >= 0.25% distance from CMP."""
        rg = RiskGuard()
        cmp = 1000.0  # 0.25% is ₹2.50

        # Exact CMP -> reject
        ok, err = rg.check_clause_1_6(1000.0, cmp)
        assert not ok
        assert "cannot be exactly equal" in (err or "")

        # Too close (< 0.25% = ₹2.50 distance)
        ok, err = rg.check_clause_1_6(1001.0, cmp)
        assert not ok
        assert "Clause 1.6 proximity violation" in (err or "")

        ok, err = rg.check_clause_1_6(998.0, cmp)
        assert not ok
        assert "Clause 1.6 proximity violation" in (err or "")

        # Sufficient distance (>= 0.25%)
        ok, err = rg.check_clause_1_6(1003.0, cmp)
        assert ok
        assert err is None

        ok, err = rg.check_clause_1_6(995.0, cmp)
        assert ok
        assert err is None

    def test_stocks_below_50_rupees(self) -> None:
        """Stocks < ₹50 require >= ₹0.09 distance from CMP."""
        rg = RiskGuard()
        cmp = 40.0

        # Exact CMP -> reject
        ok, err = rg.check_clause_1_6(40.0, cmp)
        assert not ok

        # Distance < ₹0.09 (e.g. ₹0.05)
        ok, err = rg.check_clause_1_6(40.05, cmp)
        assert not ok
        assert "sub-₹50 stock" in (err or "")

        # Distance >= ₹0.09
        ok, err = rg.check_clause_1_6(40.10, cmp)
        assert ok
        assert err is None

        ok, err = rg.check_clause_1_6(39.90, cmp)
        assert ok
        assert err is None

    def test_exact_50_rupee_boundary(self) -> None:
        """Verify exact CMP = ₹50.00 requires 0.25% (₹0.125), whereas ₹49.99 requires ₹0.09."""
        rg = RiskGuard()

        # CMP = 50.00 -> 0.25% = 0.125
        for trig in (50.10, 50.12, 49.88):
            ok, err = rg.check_clause_1_6(trig, 50.00)
            assert ok is False
            assert "Clause 1.6 proximity violation" in (err or "")

        for trig in (50.13, 49.87):
            ok, err = rg.check_clause_1_6(trig, 50.00)
            assert ok is True
            assert err is None

        # CMP = 49.99 -> sub-₹50 rule (₹0.09)
        ok, err = rg.check_clause_1_6(50.08, 49.99)
        assert ok is True
        assert err is None

        # Non-positive CMP rejected cleanly
        ok, err = rg.check_clause_1_6(10.0, 0.0)
        assert ok is False
        assert "must be finite and > 0" in (err or "")


# ── 3. Worked Reference Cases (Case A & Case B) ────────────────────────────────


class TestWorkedReferenceCases:
    """Verify exact mathematical alignment with Image 10 and project specifications."""

    def test_case_a_large_cap_capital_cap_binds(self) -> None:
        """Case A: Lower-volatility large-cap (INFY) at ₹1,550, ATR ₹32, tick ₹0.10.

        Expected:
        - Buy Trigger: ₹1,460.00 -> Buy Limit (+0.50%): ₹1,467.30
        - SL Trigger (Entry - 2xATR): ₹1,396.00 -> SL Limit (-1.50%): ₹1,375.10
        - Risk per share: ₹92.20
        - Target Trigger: ₹1,620.00 -> Target Limit (-0.20%): ₹1,616.80
        - Q_risk: floor(10,000 / 92.20) = 108 shares
        - Q_capital: floor(100,000 / 1467.30) = 68 shares
        - Sized Qty: 68 shares (CAPITAL_CAP binds)
        - Capital Deployed: ₹99,776.40 (9.98%)
        - Worst-case Loss: ₹6,269.60 (0.63%)
        - Reward-to-Risk (worst limit): 1.62x
        """
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            tick_size=0.10,
        )

        result = rg.validate_and_size(request)

        assert result.is_valid is True
        assert len(result.rejection_reasons) == 0

        # Geometry checks
        geo = result.geometry
        assert geo is not None
        assert geo.buy_trigger == 1460.00
        assert geo.buy_limit == 1467.30
        assert geo.sl_trigger == 1396.00
        assert geo.sl_limit == 1375.10
        assert geo.target_trigger == 1620.00
        assert geo.target_limit == 1616.80
        assert geo.tick_size == 0.10

        # Sizing checks
        sz = result.sizing
        assert sz is not None
        assert sz.risk_cap_qty == 108
        assert sz.capital_cap_qty == 68
        assert sz.quantity == 68
        assert sz.binding_constraint == "CAPITAL_CAP"
        assert sz.worst_case_risk_per_share == 92.20
        assert sz.capital_deployed_inr == 99776.40
        assert sz.capital_deployed_pct == 0.0998  # 9.98%
        assert sz.worst_case_risk_inr == 6269.60
        assert sz.worst_case_risk_pct == 0.0063  # 0.63%
        assert sz.reward_risk_ratio_worst == 1.62

        # Proposal payload
        assert result.proposal_payload is not None
        assert result.proposal_payload["type"] == "single"
        assert result.proposal_payload["orders"][0]["quantity"] == 68
        assert result.proposal_payload["orders"][0]["price"] == 1467.30

    def test_case_b_mid_cap_risk_cap_binds(self) -> None:
        """Case B: Higher-volatility mid-cap at ₹640, ATR ₹26, tick ₹0.05.

        Expected:
        - Buy Trigger: ₹600.00 -> Buy Limit (+0.50%): ₹603.00
        - SL Trigger (Entry - 2xATR): ₹548.00 -> SL Limit (-1.50%): ₹539.80
        - Risk per share: ₹63.20
        - Target Trigger: ₹730.00 -> Target Limit (-0.20%): ₹728.55
        - Q_risk: floor(10,000 / 63.20) = 158 shares
        - Q_capital: floor(100,000 / 603.00) = 165 shares
        - Sized Qty: 158 shares (RISK_CAP binds)
        - Capital Deployed: ₹95,274.00 (9.53%)
        - Worst-case Loss: ₹9,985.60 (1.00% / ₹9,986)
        - Reward-to-Risk (worst limit): 1.99x
        """
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="TATAMOTORS",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=640.0,
            atr=26.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=500.0,
            upper_circuit_limit=800.0,
            buy_trigger=600.0,
            target_trigger=730.0,
            tick_size=0.05,
        )

        result = rg.validate_and_size(request)

        assert result.is_valid is True
        assert len(result.rejection_reasons) == 0

        # Geometry checks
        geo = result.geometry
        assert geo is not None
        assert geo.buy_trigger == 600.00
        assert geo.buy_limit == 603.00
        assert geo.sl_trigger == 548.00
        assert geo.sl_limit == 539.80
        assert geo.target_trigger == 730.00
        assert geo.target_limit == 728.55
        assert geo.tick_size == 0.05

        # Sizing checks
        sz = result.sizing
        assert sz is not None
        assert sz.risk_cap_qty == 158
        assert sz.capital_cap_qty == 165
        assert sz.quantity == 158
        assert sz.binding_constraint == "RISK_CAP"
        assert sz.worst_case_risk_per_share == 63.20
        assert sz.capital_deployed_inr == 95274.00
        assert sz.capital_deployed_pct == 0.0953  # 9.53%
        assert sz.worst_case_risk_inr == 9985.60
        assert sz.worst_case_risk_pct == 0.0100  # 1.00%
        assert sz.reward_risk_ratio_worst == 1.99


# ── 4. Circuit Limits Clamping & Breaches ───────────────────────────────────────


class TestCircuitLimits:
    """Verify circuit limit adherence and clamping."""

    def test_buy_limit_breaches_upper_circuit(self) -> None:
        """Reject if Buy limit exceeds upper circuit."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1465.0,  # Below buy_limit of 1467.30
            buy_trigger=1460.0,
            target_trigger=1620.0,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res.rejection_reasons

    def test_sl_limit_clamped_to_lower_circuit(self) -> None:
        """Verify SL limit is safely clamped to lower circuit if raw SL limit falls below."""
        rg = RiskGuard()
        # Raw SL trigger = 1460 - 64 = 1396. Raw SL limit = 1375.10.
        # Set lower circuit to 1380.00. SL limit must be clamped to 1380.00.
        geo = rg.compute_geometry(
            buy_trigger=1460.0,
            target_trigger=1620.0,
            atr=32.0,
            tick_size=0.10,
            lower_circuit=1380.0,
            upper_circuit=1800.0,
        )
        assert geo.sl_limit == 1380.00

    def test_unaligned_circuit_clamping_stays_inside_band(self) -> None:
        """Off-tick circuits clamp sl_limit upward (ceiling) and target_limit downward (floor)."""
        rg = RiskGuard()
        geo = rg.compute_geometry(
            buy_trigger=1460.0,
            target_trigger=1620.0,
            atr=32.0,
            tick_size=0.10,
            lower_circuit=1380.02,
            upper_circuit=1615.08,
        )
        assert geo.sl_limit == 1380.10
        assert geo.sl_limit >= 1380.02
        assert geo.target_limit == 1615.00
        assert geo.target_limit <= 1615.08

    def test_stage1_lower_circuit_above_sl_trigger_rejects(self) -> None:
        """If lower_circuit > sl_trigger, clamping pushes sl_limit > sl_trigger -> reject both."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1405.0,  # > sl_trigger (1396.0)
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            tick_size=0.10,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res.rejection_reasons
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res.rejection_reasons

    def test_stage1_target_and_sl_limit_circuit_breaches_reject(self) -> None:
        """Stage-1 must check sl_limit, target_trigger, and target_limit against circuit limits."""
        rg = RiskGuard()
        # target_trigger=1620 > upper_circuit=1600, while buy_limit=1467.3 <= 1600
        req_tgt = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1600.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            tick_size=0.10,
        )
        res_tgt = rg.validate_and_size(req_tgt)
        assert res_tgt.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res_tgt.rejection_reasons
        assert any("target_trigger" in d for d in res_tgt.rejection_details)

        # target_trigger=1600.00 <= upper_circuit=1600.00 passes, whereas target_trigger=1600.10 > 1600.00 fails
        req_sl = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1380.0,
            upper_circuit_limit=1616.90,
            buy_trigger=1460.0,
            target_trigger=1617.0,  # > upper_circuit=1616.90, while target_limit=1613.80 <= 1616.90
            tick_size=0.10,
        )
        res_sl = rg.validate_and_size(req_sl)
        assert res_sl.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res_sl.rejection_reasons


# ── 5. Concentration & Cash Commitment Guardrails ──────────────────────────────


class TestConcentrationAndCashGuardrails:
    """Verify single-stock, sector, and pending-GTT cash ceilings."""

    def test_single_stock_10_percent_cap_exceeded(self) -> None:
        """Reject if existing holdings + new order exceeds 10% portfolio capital."""
        rg = RiskGuard()
        # Case A: new order is ₹99,776.40 (9.98%).
        # If user already holds 20 shares @ ₹1,550 (₹31,000), total exceeds ₹1,00,000.
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            existing_holding_qty=20,  # ₹31,000
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CAPITAL_CAP_EXCEEDED in res.rejection_reasons
        assert any("Single-stock 10% cap exceeded" in s for s in res.rejection_details)

    def test_sector_25_percent_cap_exceeded(self) -> None:
        """Reject if existing sector exposure + new order exceeds 25% portfolio capital."""
        rg = RiskGuard()
        # Portfolio 10L. 25% cap is ₹2,50,000.
        # Existing IT sector value is ₹2,00,000.
        # New order is ₹99,776.40. Total = ₹2,99,776 > ₹2,50,000.
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            sector="Information Technology",
            existing_sector_value=200000.0,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.SECTOR_CAP_EXCEEDED in res.rejection_reasons
        assert any("Sector 25% cap exceeded" in s for s in res.rejection_details)

    def test_pending_buy_cash_commitment_exhaustion(self, tmp_path: Path) -> None:
        """Reject if active pending Buy GTT commitments + new order exceeds available cash."""
        # Setup SQLite ledger with pending buy commits
        db_file = tmp_path / "test_cash.db"
        ledger = SQLiteLedger(db_file)
        ledger.commit_pending_buy_cash("TCS", allocated_cash=850000.0)

        total_pending = ledger.get_total_pending_buy_cash()
        assert total_pending == 850000.0

        rg = RiskGuard()
        # Available cash = 900,000. Pending = 850,000. Remaining = 50,000.
        # Case A requires ~99,776.40 -> should reject!
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=900000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            total_pending_buy_cash=total_pending,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.INSUFFICIENT_CASH_PENDING_GTT in res.rejection_reasons
        assert any("Pending GTT cash commitment exceeded" in s for s in res.rejection_details)

    def test_pending_stock_commits_triggers_capital_cap(self) -> None:
        """Pending stock commits count toward the 10% single-stock cap."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            pending_stock_commits=10000.0,  # + 99,776.40 > 100,000
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CAPITAL_CAP_EXCEEDED in res.rejection_reasons

    def test_pending_sector_commits_triggers_sector_cap(self) -> None:
        """Pending sector commits count toward the 25% sector concentration cap."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            sector="Information Technology",
            pending_sector_commits=160000.0,  # + 99,776.40 > 250,000
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.SECTOR_CAP_EXCEEDED in res.rejection_reasons

    def test_ledger_pending_sector_commits_fallback_and_fail_closed(self, tmp_path: Path) -> None:
        """RiskGuard falls back to SQLiteLedger pending sector commits and fails closed on error."""
        ledger = SQLiteLedger(tmp_path / "sector_commits.db")
        ledger.commit_pending_buy_cash("TCS", 160000.0, trigger_id=301, sector="Information Technology")
        ledger.commit_pending_buy_cash("HDFCBANK", 50000.0, trigger_id=302, sector=None)

        rg = RiskGuard(ledger=ledger)
        req = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            sector="information technology",
            pending_sector_commits=0.0,
        )
        res = rg.validate_and_size(req)
        assert res.is_valid is False
        assert RejectionReason.SECTOR_CAP_EXCEEDED in res.rejection_reasons

        # Sector without pending commits (HDFCBANK has sector=None) should NOT trip IT sector cap
        req_bank = RiskValidationRequest(
            tradingsymbol="ICICIBANK",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            sector="Banking",
            pending_sector_commits=0.0,
        )
        assert rg.validate_and_size(req_bank).is_valid is True

        # Fail closed when ledger.get_pending_buy_commits raises
        class _BrokenLedger:
            def get_total_pending_buy_cash(self) -> float:
                return 0.0

            def get_pending_buy_commits(self) -> list[dict[str, object]]:
                raise RuntimeError("sqlite read error")

        rg_broken = RiskGuard(ledger=_BrokenLedger())  # type: ignore[arg-type]
        res_broken = rg_broken.validate_and_size(req)
        assert res_broken.is_valid is False
        assert RejectionReason.SECTOR_CAP_EXCEEDED in res_broken.rejection_reasons


# ── 6. 30-Second Duplicate Order Suppression ───────────────────────────────────


class TestDuplicateSuppression:
    """Verify suppression of identical orders placed within the 30-second window."""

    def test_duplicate_order_within_30s_is_suppressed(self) -> None:
        rg = RiskGuard(duplicate_window_sec=30)
        t0 = 1000.0

        req1 = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            custom_timestamp=t0,
        )
        res1 = rg.validate_and_size(req1)
        assert res1.is_valid is True

        # Second request 15 seconds later -> suppressed
        req2 = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            custom_timestamp=t0 + 15.0,
        )
        res2 = rg.validate_and_size(req2)
        assert res2.is_valid is False
        assert RejectionReason.DUPLICATE_ORDER_SUPPRESSED in res2.rejection_reasons

        # Third request 35 seconds later -> allowed
        req3 = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            custom_timestamp=t0 + 35.0,
        )
        res3 = rg.validate_and_size(req3)
        assert res3.is_valid is True

    def test_ledger_backed_30s_dedup_and_pending_cash_fallback(self, tmp_path: Path) -> None:
        """Verify SQLiteLedger-backed 30s dedup across instances, excluding REJECT/DELETE rows."""
        db_file = tmp_path / "dedup_ledger.db"
        ledger = SQLiteLedger(db_file)

        def _make_req(symbol: str = "INFY", stage: GTTStage = GTTStage.STAGE_1_BUY_DIP) -> RiskValidationRequest:
            return RiskValidationRequest(
                tradingsymbol=symbol,
                stage=stage,
                cmp=1550.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1200.0,
                upper_circuit_limit=1900.0,
                buy_trigger=1460.0,
                target_trigger=1620.0,
                requested_sell_qty=68 if stage == GTTStage.STAGE_2_SELL_OCO else None,
                existing_holding_qty=68 if stage == GTTStage.STAGE_2_SELL_OCO else 0,
            )

        # 1. REJECT and DELETE rows must NOT trigger duplicate suppression
        ledger.log_gtt_action(
            trigger_id=0,
            action="REJECT",
            stage=1,
            tradingsymbol="INFY",
            trigger_price=0.0,
            limit_price=0.0,
            quantity=0,
            status="REJECTED_BY_USER",
        )
        ledger.log_gtt_action(
            trigger_id=100,
            action="DELETE",
            stage=1,
            tradingsymbol="INFY",
            trigger_price=1460.0,
            limit_price=1467.3,
            quantity=68,
            status="DRY_RUN_DELETED",
        )
        rg1 = RiskGuard(duplicate_window_sec=30, ledger=ledger)
        res_allowed = rg1.validate_and_size(_make_req("INFY", GTTStage.STAGE_1_BUY_DIP))
        assert res_allowed.is_valid is True

        # Verify validate_and_size remained strictly read-only on gtt_audit_log
        assert len(ledger.get_gtt_audit_history("INFY")) == 2

        # 2. A real placement row in gtt_audit_log MUST suppress fresh RiskGuard instances within 30s
        ledger.log_gtt_action(
            trigger_id=101,
            action="BUY",
            stage=1,
            tradingsymbol="INFY",
            trigger_price=1460.0,
            limit_price=1467.3,
            quantity=68,
            status="DRY_RUN_PLACED",
        )
        rg2 = RiskGuard(duplicate_window_sec=30, ledger=ledger)
        res_dup = rg2.validate_and_size(_make_req("INFY", GTTStage.STAGE_1_BUY_DIP))
        assert res_dup.is_valid is False
        assert RejectionReason.DUPLICATE_ORDER_SUPPRESSED in res_dup.rejection_reasons

        # Different stage or symbol is NOT suppressed by INFY Stage 1 placement
        res_stage2 = rg2.validate_and_size(_make_req("INFY", GTTStage.STAGE_2_SELL_OCO))
        assert res_stage2.is_valid is True
        res_tcs = rg2.validate_and_size(_make_req("TCS", GTTStage.STAGE_1_BUY_DIP))
        assert res_tcs.is_valid is True

        # 3. Pending stock commit fallback from ledger when request.pending_stock_commits == 0.0
        ledger.commit_pending_buy_cash("TCS", allocated_cash=10000.0, trigger_id=201)
        rg3 = RiskGuard(duplicate_window_sec=30, ledger=ledger)
        res_stock_cap = rg3.validate_and_size(_make_req("TCS", GTTStage.STAGE_1_BUY_DIP))
        assert res_stock_cap.is_valid is False
        assert RejectionReason.CAPITAL_CAP_EXCEEDED in res_stock_cap.rejection_reasons

        # 4. Pending buy cash fallback from ledger when request.total_pending_buy_cash == 0.0
        ledger.commit_pending_buy_cash("WIPRO", allocated_cash=950000.0, trigger_id=202)
        res_cash = rg3.validate_and_size(_make_req("HDFCBANK", GTTStage.STAGE_1_BUY_DIP))
        assert res_cash.is_valid is False
        assert RejectionReason.INSUFFICIENT_CASH_PENDING_GTT in res_cash.rejection_reasons

        # 5. M1 has_recent_gtt_proposal fast-path check
        class _FastLedger:
            def has_recent_gtt_proposal(
                self, symbol: str, stage: int, window_seconds: int = 30, now_iso: str | None = None
            ) -> bool:
                return symbol == "INFY" and stage == 1 and window_seconds == 30

        rg_fast = RiskGuard(duplicate_window_sec=30, ledger=_FastLedger())  # type: ignore[arg-type]
        res_fast_dup = rg_fast.validate_and_size(_make_req("INFY", GTTStage.STAGE_1_BUY_DIP))
        assert res_fast_dup.is_valid is False
        assert RejectionReason.DUPLICATE_ORDER_SUPPRESSED in res_fast_dup.rejection_reasons


# ── 7. BSE Corporate Action Blackout ───────────────────────────────────────────


class TestCorporateActionBlackout:
    """Verify rejection during board meetings, splits, bonuses, or extraordinary dividends."""

    def test_board_meeting_within_5_days_blackout(self) -> None:
        rg = RiskGuard()
        today = date(2026, 11, 23)
        events = [
            {
                "category": "board_meeting",
                "title": "Board Meeting for Q2 Financial Results",
                "date": (today + timedelta(days=3)).isoformat(),
            }
        ]
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=events,
            current_date=today,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res.rejection_reasons
        assert any("Board meeting scheduled" in s for s in res.rejection_details)

    def test_stock_split_blackout(self) -> None:
        rg = RiskGuard()
        today = date(2026, 11, 23)
        events = [
            {
                "category": "corporate_action",
                "title": "Sub-division / Stock Split of Equity Shares 1:5",
                "date": (today + timedelta(days=2)).isoformat(),
            }
        ]
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=events,
            current_date=today,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res.rejection_reasons

    def test_extraordinary_dividend_above_2_percent_blackout(self) -> None:
        rg = RiskGuard()
        today = date(2026, 11, 23)
        # CMP is 1550. 2% is ₹31.00. Dividend of ₹40 exceeds 2%.
        events = [
            {
                "category": "dividend",
                "title": "Interim Dividend Declaration",
                "dividend_amount": 40.0,
                "date": (today + timedelta(days=4)).isoformat(),
            }
        ]
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=events,
            current_date=today,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res.rejection_reasons

    def test_distant_event_is_not_blacked_out(self) -> None:
        rg = RiskGuard()
        today = date(2026, 11, 23)
        # Event 30 days away is outside 5-day blackout window
        events = [
            {
                "category": "board_meeting",
                "title": "Routine Board Meeting",
                "date": (today + timedelta(days=30)).isoformat(),
            }
        ]
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=events,
            current_date=today,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is True

    def test_5_trading_sessions_weekend_spanning_blackout(self) -> None:
        """5 Mon-Fri trading sessions from Thu 2026-11-26 extend through Thu 2026-12-03."""
        rg = RiskGuard()
        today = date(2026, 11, 26)  # Thursday

        def _req(ev_date: date) -> RiskValidationRequest:
            return RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_1_BUY_DIP,
                cmp=1550.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1300.0,
                upper_circuit_limit=1800.0,
                buy_trigger=1460.0,
                target_trigger=1620.0,
                corporate_events=[
                    {
                        "category": "board_meeting",
                        "title": "Board Meeting to consider Financial Results",
                        "date": ev_date.isoformat(),
                    }
                ],
                current_date=today,
            )

        # 4 trading sessions ahead (Wed 2026-12-02, 6 calendar days) -> blackout
        res_4 = rg.validate_and_size(_req(date(2026, 12, 2)))
        assert res_4.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res_4.rejection_reasons

        # 5 trading sessions ahead (Thu 2026-12-03, 7 calendar days) -> blackout
        res_5 = rg.validate_and_size(_req(date(2026, 12, 3)))
        assert res_5.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res_5.rejection_reasons

        # 6 trading sessions ahead (Fri 2026-12-04) -> outside 5-session window
        res_6 = rg.validate_and_size(_req(date(2026, 12, 4)))
        assert res_6.is_valid is True

    def test_corporate_event_dataclass_with_datetime_date(self) -> None:
        """CorporateEvent dataclass with datetime.date field must not raise TypeError."""
        @dataclass
        class _CorporateEventObj:
            title: str
            category: str
            description: str
            url: str
            date: datetime
            symbol: str

        rg = RiskGuard()
        today = date(2026, 11, 26)
        ev = _CorporateEventObj(
            title="Board Meeting for Quarterly Financial Results",
            category="board_meeting",
            description="Consideration of unaudited financial results",
            url="https://www.bseindia.com/example.pdf",
            date=datetime(2026, 11, 28, 15, 30),
            symbol="INFY",
        )
        req = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=[ev],
            current_date=today,
        )
        res = rg.validate_and_size(req)
        assert res.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res.rejection_reasons

    @pytest.mark.parametrize(
        "title",
        [
            "Scheme of Amalgamation",
            "Proposed Merger with Subsidiary",
            "Demerger of Consumer Business",
        ],
    )
    def test_amalgamation_merger_demerger_blackout(self, title: str) -> None:
        rg = RiskGuard()
        today = date(2026, 11, 26)
        req = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            corporate_events=[{"category": "merger", "title": title, "date": "2026-11-28"}],
            current_date=today,
        )
        res = rg.validate_and_size(req)
        assert res.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res.rejection_reasons

    def test_regex_dividend_above_2_percent_and_non_false_positives(self) -> None:
        """Regex parses ₹ / Rs. dividends >2% while ignoring face-value and aggregate crore/lakh amounts."""
        today = date(2026, 11, 26)  # CMP=1550 -> 2% threshold is ₹31.00

        def _check(title: str, desc: str = "") -> RiskValidationResult:
            rg = RiskGuard()
            return rg.validate_and_size(
                RiskValidationRequest(
                    tradingsymbol="INFY",
                    stage=GTTStage.STAGE_1_BUY_DIP,
                    cmp=1550.0,
                    atr=32.0,
                    portfolio_capital=1000000.0,
                    available_cash=1000000.0,
                    lower_circuit_limit=1300.0,
                    upper_circuit_limit=1800.0,
                    buy_trigger=1460.0,
                    target_trigger=1620.0,
                    corporate_events=[
                        {
                            "category": "dividend",
                            "title": title,
                            "description": desc,
                            "date": "2026-11-28",
                        }
                    ],
                    current_date=today,
                )
            )

        # >2% with ₹ symbol -> blackout
        res_rupee = _check("Special Dividend of ₹40 per share")
        assert res_rupee.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res_rupee.rejection_reasons

        # >2% with Rs. symbol & face value clause -> must pick ₹35.50, not ₹10 face value
        res_rs = _check(
            "Interim Dividend",
            "Rs. 35.50 per equity share of face value of ₹10 each",
        )
        assert res_rs.is_valid is False
        assert RejectionReason.CORPORATE_ACTION_BLACKOUT in res_rs.rejection_reasons

        # Aggregate payout Rs. 500 crore + <=2% dividend ₹15 -> must NOT false-positive
        res_agg = _check(
            "Interim Dividend of ₹15 per share",
            "Total payout of Rs. 500 crore on equity shares of Face Value Rs. 10 each",
        )
        assert res_agg.is_valid is True

        # Face value Rs. 100 alone (without per-share amount) -> must NOT false-positive
        res_fv = _check(
            "Dividend record date intimation",
            "Equity shares of Face Value Rs. 100 each",
        )
        assert res_fv.is_valid is True

        # Suffix F.V. Rs. 100/- without per-share dividend -> must NOT false-positive
        res_fv_suffix = _check(
            "Dividend record date intimation",
            "Equity shares of Rs. 100/- F.V.",
        )
        assert res_fv_suffix.is_valid is True


# ── 8. Stage-2 CNC Holdings Check & Sell OCO Validation ────────────────────────


class TestStage2HoldingsCheck:
    """Verify strict Stage-2 CNC Sell OCO validation and holdings guardrail."""

    def test_insufficient_holdings_rejected(self) -> None:
        """Reject Stage-2 Sell OCO if live holdings < requested sell quantity."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_2_SELL_OCO,
            cmp=1500.0,
            atr=30.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1200.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            requested_sell_qty=50,
            existing_holding_qty=30,  # Only 30 shares in demat holdings!
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.STAGE_2_INSUFFICIENT_HOLDINGS in res.rejection_reasons
        assert any("Stage 2 CNC holding check failed" in s for s in res.rejection_details)

    def test_sufficient_holdings_creates_two_leg_oco_payload(self) -> None:
        """Approve Stage-2 Sell OCO when live holdings >= requested sell quantity."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_2_SELL_OCO,
            cmp=1500.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1200.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            requested_sell_qty=68,
            existing_holding_qty=68,  # Exactly matches holdings
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is True
        assert res.sizing is None
        assert res.proposal_payload is not None
        assert res.proposal_payload["type"] == "two-leg"
        assert res.proposal_payload["stage"] == GTTStage.STAGE_2_SELL_OCO.value

        orders = res.proposal_payload["orders"]
        assert len(orders) == 2
        assert orders[0]["transaction_type"] == "SELL"
        assert orders[0]["quantity"] == 68
        assert orders[0]["product"] == "CNC"
        assert orders[1]["transaction_type"] == "SELL"
        assert orders[1]["quantity"] == 68

    def test_stage2_price_bounds_violations_rejected(self) -> None:
        """Reject Stage-2 Sell OCO if OCO bounds (0 < sl_limit <= sl_trigger < cmp < target_limit <= target_trigger) fail."""
        rg = RiskGuard()

        # 1. sl_trigger >= cmp (1460 - 2*20 = 1420 >= 1400)
        res_sl_high = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1400.0,
                atr=20.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1100.0,
                upper_circuit_limit=1700.0,
                buy_trigger=1460.0,
                target_trigger=1620.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_sl_high.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_sl_high.rejection_reasons

        # 2. target_trigger <= cmp
        res_tgt_low = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1500.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1200.0,
                upper_circuit_limit=1800.0,
                buy_trigger=1460.0,
                target_trigger=1490.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_tgt_low.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_tgt_low.rejection_reasons

        # 3. sl_trigger <= 0 (buy_trigger=20, atr=15 -> sl_trigger=-10)
        res_sl_neg = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="PENNY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=20.0,
                atr=15.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=10.0,
                upper_circuit_limit=30.0,
                buy_trigger=20.0,
                target_trigger=25.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_sl_neg.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_sl_neg.rejection_reasons

    def test_stage2_circuit_breach_and_clause_1_6_rejected(self) -> None:
        """Verify Stage-2 enforces circuit limits and Clause 1.6 proximity on both legs."""
        rg = RiskGuard()

        # SL trigger below lower_circuit
        res_lc = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1500.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1410.0,  # sl_trigger = 1396.0 < 1410.0
                upper_circuit_limit=1800.0,
                buy_trigger=1460.0,
                target_trigger=1620.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_lc.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res_lc.rejection_reasons

        # Target trigger above upper_circuit
        res_uc = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1500.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1200.0,
                upper_circuit_limit=1600.0,  # target_trigger = 1620.0 > 1600.0
                buy_trigger=1460.0,
                target_trigger=1620.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_uc.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res_uc.rejection_reasons

        # Clause 1.6 violation on SL leg: cmp=1503.0 (0.25%=3.7575), sl_trigger=1500.0 (diff=3.0 < 3.7575)
        res_c16 = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1503.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1200.0,
                upper_circuit_limit=1800.0,
                buy_trigger=1560.0,  # sl_trigger = 1500.0
                target_trigger=1650.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_c16.is_valid is False
        assert RejectionReason.CLAUSE_1_6_PROXIMITY_VIOLATION in res_c16.rejection_reasons

    def test_stage2_custom_sl_trigger_override_and_trailing_stop(self) -> None:
        """Stage-2 Sell OCO supports custom sl_trigger override (e.g. Chandelier trailing stop)."""
        rg = RiskGuard()
        res = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1700.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1350.0,
                upper_circuit_limit=2050.0,
                buy_trigger=None,
                target_trigger=1800.0,
                sl_trigger=1625.0,
                requested_sell_qty=20,
                existing_holding_qty=20,
            )
        )
        assert res.is_valid is True
        assert res.geometry is not None
        assert res.geometry.sl_trigger == 1625.0
        assert res.geometry.sl_limit == 1600.60  # 1625 * 0.985 = 1600.625 -> 1600.60 on 0.10 tick

        # Reject invalid/non-positive/NaN/bool sl_trigger
        for bad_sl in (0.0, -100.0, float("nan"), True):
            res_bad = rg.validate_and_size(
                RiskValidationRequest(
                    tradingsymbol="INFY",
                    stage=GTTStage.STAGE_2_SELL_OCO,
                    cmp=1700.0,
                    atr=30.0,
                    portfolio_capital=1000000.0,
                    available_cash=1000000.0,
                    lower_circuit_limit=1350.0,
                    upper_circuit_limit=2050.0,
                    target_trigger=1800.0,
                    sl_trigger=bad_sl,  # type: ignore[arg-type]
                    requested_sell_qty=20,
                    existing_holding_qty=20,
                )
            )
            assert res_bad.is_valid is False
            assert RejectionReason.INVALID_PRICE_GEOMETRY in res_bad.rejection_reasons

        # Reject sl_trigger >= cmp
        res_ge_cmp = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1700.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1350.0,
                upper_circuit_limit=2050.0,
                target_trigger=1800.0,
                sl_trigger=1700.0,
                requested_sell_qty=20,
                existing_holding_qty=20,
            )
        )
        assert res_ge_cmp.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_ge_cmp.rejection_reasons

        # Reject sl_trigger < lower_circuit
        res_below_lc = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1700.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1500.0,
                upper_circuit_limit=2050.0,
                target_trigger=1800.0,
                sl_trigger=1480.0,
                requested_sell_qty=20,
                existing_holding_qty=20,
            )
        )
        assert res_below_lc.is_valid is False
        assert RejectionReason.CIRCUIT_LIMIT_BREACH in res_below_lc.rejection_reasons

        # Reject Clause 1.6 violation on sl_trigger (cmp=1700, 0.25% = 4.25; diff=2.0 < 4.25)
        res_c16_sl = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1700.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1350.0,
                upper_circuit_limit=2050.0,
                target_trigger=1800.0,
                sl_trigger=1698.0,
                requested_sell_qty=20,
                existing_holding_qty=20,
            )
        )
        assert res_c16_sl.is_valid is False
        assert RejectionReason.CLAUSE_1_6_PROXIMITY_VIOLATION in res_c16_sl.rejection_reasons

        # Fallback when sl_trigger=None uses cmp - 2 * atr = 1640.0
        rg.reset_duplicate_history()
        res_default = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1700.0,
                atr=30.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1350.0,
                upper_circuit_limit=2050.0,
                target_trigger=1800.0,
                sl_trigger=None,
                requested_sell_qty=20,
                existing_holding_qty=20,
            )
        )
        assert res_default.is_valid is True
        assert res_default.geometry is not None
        assert res_default.geometry.sl_trigger == 1640.0


# ── 9. Edge Cases & Sanity Rejections ──────────────────────────────────────────


class TestEdgeCases:
    """Verify defensive handling of zero sizing, zero ATR, and negative prices."""

    def test_zero_capital_sizes_zero_shares_and_rejects(self) -> None:
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=500.0,  # Too small to buy 1 share of ₹1467.30
            available_cash=500.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.ZERO_QUANTITY_SIZED in res.rejection_reasons

    def test_invalid_target_below_buy_trigger_rejects(self) -> None:
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1400.0,  # Below buy trigger!
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res.rejection_reasons

    @pytest.mark.parametrize(
        "bad_tick",
        [0.0, -0.05, 0.03, float("nan"), float("inf"), True],
    )
    def test_invalid_tick_size_rejected(self, bad_tick: object) -> None:
        """Non-positive, non-finite, bool, or non-NSE tick_size emits INVALID_TICK_SIZE."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1550.0,
            atr=32.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=1300.0,
            upper_circuit_limit=1800.0,
            buy_trigger=1460.0,
            target_trigger=1620.0,
            tick_size=bad_tick,  # type: ignore[arg-type]
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is False
        assert RejectionReason.INVALID_TICK_SIZE in res.rejection_reasons

    def test_lagged_valid_nse_tick_size_accepted(self) -> None:
        """Valid NSE tick size from /instruments (e.g. 0.05 at ₹1020) is accepted."""
        rg = RiskGuard()
        request = RiskValidationRequest(
            tradingsymbol="INFY",
            stage=GTTStage.STAGE_1_BUY_DIP,
            cmp=1020.0,
            atr=15.0,
            portfolio_capital=1000000.0,
            available_cash=1000000.0,
            lower_circuit_limit=800.0,
            upper_circuit_limit=1250.0,
            buy_trigger=1010.0,
            target_trigger=1100.0,
            tick_size=0.05,
        )
        res = rg.validate_and_size(request)
        assert res.is_valid is True
        assert res.geometry is not None
        assert res.geometry.tick_size == 0.05

    def test_non_finite_or_non_positive_inputs_rejected_cleanly(self) -> None:
        """Non-finite or non-positive cmp/atr/circuits emit INVALID_PRICE_GEOMETRY without crashing."""
        rg = RiskGuard()
        res_nan = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_1_BUY_DIP,
                cmp=float("nan"),
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1300.0,
                upper_circuit_limit=1800.0,
                buy_trigger=1460.0,
                target_trigger=1620.0,
            )
        )
        assert res_nan.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_nan.rejection_reasons

        res_inv_circ = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="INFY",
                stage=GTTStage.STAGE_2_SELL_OCO,
                cmp=1500.0,
                atr=32.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=1800.0,
                upper_circuit_limit=1200.0,  # lower > upper
                buy_trigger=1460.0,
                target_trigger=1620.0,
                requested_sell_qty=10,
                existing_holding_qty=10,
            )
        )
        assert res_inv_circ.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_inv_circ.rejection_reasons

    def test_stage1_custom_sl_trigger_override(self) -> None:
        """Stage-1 Buy supports custom sl_trigger override for Q_risk sizing and rejects sl >= buy."""
        rg = RiskGuard()
        res = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="MIDCAP",
                stage=GTTStage.STAGE_1_BUY_DIP,
                cmp=640.0,
                atr=18.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=450.0,
                upper_circuit_limit=800.0,
                buy_trigger=600.0,
                target_trigger=700.0,
                sl_trigger=550.0,
            )
        )
        assert res.is_valid is True
        assert res.geometry is not None
        assert res.geometry.sl_trigger == 550.0
        assert res.sizing is not None
        # buy_limit = 603.0, sl_limit = 541.75 -> risk_per_share = 61.25 -> Q_risk = floor(10000 / 61.25) = 163
        assert res.sizing.risk_cap_qty == 163

        res_bad = rg.validate_and_size(
            RiskValidationRequest(
                tradingsymbol="MIDCAP",
                stage=GTTStage.STAGE_1_BUY_DIP,
                cmp=640.0,
                atr=18.0,
                portfolio_capital=1000000.0,
                available_cash=1000000.0,
                lower_circuit_limit=450.0,
                upper_circuit_limit=800.0,
                buy_trigger=600.0,
                target_trigger=700.0,
                sl_trigger=600.0,
            )
        )
        assert res_bad.is_valid is False
        assert RejectionReason.INVALID_PRICE_GEOMETRY in res_bad.rejection_reasons
