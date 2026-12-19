"""Regression tests for sector threading and ledger wiring in production hooks.

Covers:
1. GTTExecutor live/dry-run Stage-1 placements persist payload.sector into
   pending_buy_commits.sector, and RiskGuard's ledger sector-cap fallback
   sums those live commits (previously always 0.0 because sector was never
   passed to ledger.commit_pending_buy_cash).
2. Sector resolution at execute time: workflow state -> persisted screener
   cache -> static STOCK_SECTORS map, with None when genuinely unknown.
3. JobScheduler-constructed RiskGuard has the scheduler ledger attached so
   pending-commit caps and duplicate suppression read the live database.
4. risk_guard_node records validated proposals into the gtt_proposals table.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from src.agents.workflows.gtt_approval_workflow import resolve_order_sector, risk_guard_node
from src.audit.trade_logger import TradeAuditLogger
from src.broker.gtt_executor import GTTExecutor, GTTOrderPayload
from src.config.settings import Settings
from src.risk.risk_guard import GTTStage, RejectionReason, RiskGuard, RiskValidationRequest
from src.scheduler.scheduler import JobScheduler
from src.storage.ledger import SQLiteLedger

# ── Helpers ───────────────────────────────────────────────────────────────────


def _valid_request(**overrides: object) -> RiskValidationRequest:
    """Build a RiskGuard request that passes all caps except explicit overrides."""
    params: dict[str, object] = {
        "tradingsymbol": "INFY",
        "stage": GTTStage.STAGE_1_BUY_DIP,
        "cmp": 1550.0,
        "atr": 32.0,
        "portfolio_capital": 1000000.0,
        "available_cash": 1000000.0,
        "lower_circuit_limit": 1300.0,
        "upper_circuit_limit": 1800.0,
        "buy_trigger": 1460.0,
        "target_trigger": 1620.0,
    }
    params.update(overrides)
    return RiskValidationRequest(**params)  # type: ignore[arg-type]


def _fetch_rows(db_path: Path, query: str) -> list[dict[str, object]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(query).fetchall()]
    finally:
        conn.close()


# ── 1. Executor -> pending_buy_commits.sector -> RiskGuard cap fallback ──────


class TestExecutorSectorPersistence:
    @pytest.mark.asyncio
    async def test_live_commit_persists_sector_and_trips_sector_cap(self, tmp_path: Path) -> None:
        """Live Stage-1 placement stores payload.sector; RiskGuard ledger
        fallback sums it and rejects a further order in the same sector."""
        db_path = tmp_path / "sector_live.db"
        log_path = tmp_path / "sector_live.jsonl"
        ledger = SQLiteLedger(db_path)
        mock_client = AsyncMock()
        mock_client.place_gtt_order.return_value = {"trigger_id": 12345678}
        settings = Settings(dry_run=False, db_path=db_path, audit_log_path=log_path)

        executor = GTTExecutor(
            kite_client=mock_client,
            ledger=ledger,
            trade_logger=TradeAuditLogger(log_path),
            settings=settings,
        )
        payload = GTTOrderPayload(
            tradingsymbol="TCS",
            trigger_values=[1480.0],
            limit_prices=[1500.0],
            quantities=[200],  # ₹3,00,000 committed to IT sector
            stage=1,
            allocated_cash=300000.0,
            sector="Information Technology",
        )
        res = await executor.place_gtt(payload)
        assert res.success is True
        assert res.dry_run is False

        commits = ledger.get_pending_buy_commits(tradingsymbol="TCS")
        assert len(commits) == 1
        assert commits[0]["sector"] == "Information Technology"

        # RiskGuard with the SAME ledger must now sum the IT-sector commit
        # via its fallback and trip the 25% sector cap (0 + 300000 + ~99776).
        rg = RiskGuard(ledger=ledger)
        req = _valid_request(sector="Information Technology", pending_sector_commits=0.0)
        out = rg.validate_and_size(req)
        assert out.is_valid is False
        assert RejectionReason.SECTOR_CAP_EXCEEDED in out.rejection_reasons

    @pytest.mark.asyncio
    async def test_dry_run_commit_persists_sector(self, tmp_path: Path) -> None:
        """Dry-run Stage-1 placements store sector too (audit parity)."""
        db_path = tmp_path / "sector_dry.db"
        log_path = tmp_path / "sector_dry.jsonl"
        ledger = SQLiteLedger(db_path)
        settings = Settings(dry_run=True, db_path=db_path, audit_log_path=log_path)
        executor = GTTExecutor(ledger=ledger, trade_logger=TradeAuditLogger(log_path), settings=settings)

        payload = GTTOrderPayload(
            tradingsymbol="INFY",
            trigger_values=[1480.0],
            limit_prices=[1500.0],
            quantities=[50],
            stage=1,
            allocated_cash=75000.0,
            sector="IT",
        )
        res = await executor.place_gtt(payload)
        assert res.success is True

        commits = ledger.get_pending_buy_commits(tradingsymbol="INFY")
        assert len(commits) == 1
        assert commits[0]["sector"] == "IT"

    @pytest.mark.asyncio
    async def test_payload_without_sector_keeps_column_null(self, tmp_path: Path) -> None:
        """Backward compatibility: callers that omit sector still work (NULL)."""
        db_path = tmp_path / "sector_none.db"
        log_path = tmp_path / "sector_none.jsonl"
        ledger = SQLiteLedger(db_path)
        settings = Settings(dry_run=True, db_path=db_path, audit_log_path=log_path)
        executor = GTTExecutor(ledger=ledger, trade_logger=TradeAuditLogger(log_path), settings=settings)

        payload = GTTOrderPayload(
            tradingsymbol="WIPRO",
            trigger_values=[240.0],
            limit_prices=[241.0],
            quantities=[100],
            stage=1,
            allocated_cash=24100.0,
        )
        res = await executor.place_gtt(payload)
        assert res.success is True

        commits = ledger.get_pending_buy_commits(tradingsymbol="WIPRO")
        assert len(commits) == 1
        assert commits[0]["sector"] is None


# ── 2. Execute-time sector resolution ────────────────────────────────────────


class TestResolveOrderSector:
    def test_state_sector_wins(self, tmp_path: Path) -> None:
        ledger = SQLiteLedger(tmp_path / "sec1.db")
        assert resolve_order_sector("TCS", ledger, state_sector=" Software ") == "Software"

    def test_screener_cache_fallback(self, tmp_path: Path) -> None:
        ledger = SQLiteLedger(tmp_path / "sec2.db")
        ledger.set_screener_cache("WIPRO", {"sector": "IT", "pe_ratio": 25.0})
        assert resolve_order_sector("WIPRO", ledger, state_sector=None) == "IT"

    def test_static_map_fallback(self, tmp_path: Path) -> None:
        ledger = SQLiteLedger(tmp_path / "sec3.db")
        # RELIANCE maps to "Energy" in watchlist_suggestion.STOCK_SECTORS.
        assert resolve_order_sector("RELIANCE", ledger) == "Energy"

    def test_unknown_symbol_returns_none(self, tmp_path: Path) -> None:
        ledger = SQLiteLedger(tmp_path / "sec4.db")
        assert resolve_order_sector("ZZZZZZ", ledger, state_sector="Other") is None


# ── 3. Scheduler-constructed RiskGuard carries the ledger ────────────────────


class TestSchedulerRiskGuardWiring:
    def test_scheduler_risk_guard_has_ledger_attached(self, tmp_path: Path) -> None:
        """JobScheduler must attach its own ledger to the default RiskGuard."""
        db = SQLiteLedger(tmp_path / "sched_wiring.db")
        settings = Settings(dry_run=True)
        scheduler = JobScheduler(settings=settings, ledger=db)
        assert scheduler.risk_guard is not None
        assert scheduler.risk_guard.ledger is db

    def test_explicit_risk_guard_still_respected(self, tmp_path: Path) -> None:
        db = SQLiteLedger(tmp_path / "sched_explicit.db")
        settings = Settings(dry_run=True)
        custom_rg = RiskGuard(ledger=db)
        scheduler = JobScheduler(settings=settings, ledger=db, risk_guard=custom_rg)
        assert scheduler.risk_guard is custom_rg


# ── 4. risk_guard_node writes gtt_proposals via ledger ───────────────────────


class TestWorkflowProposalRecording:
    @pytest.mark.asyncio
    async def test_validated_proposal_recorded_in_gtt_proposals(self, tmp_path: Path) -> None:
        """risk_guard_node passes its ledger to RiskGuard and records the
        validated proposal into gtt_proposals AFTER validation succeeds."""
        db_path = tmp_path / "proposal_rec.db"
        log_path = tmp_path / "proposal_rec.jsonl"
        settings = Settings(dry_run=True, db_path=db_path, audit_log_path=log_path)

        state: dict[str, object] = {
            "symbol": "INFY",
            "stage": 1,
            "cmp": 1550.0,
            "atr": 32.0,
            "portfolio_capital": 1000000.0,
            "available_cash": 1000000.0,
            "lower_circuit": 1300.0,
            "upper_circuit": 1800.0,
            "buy_trigger": 1460.0,
            "target_trigger": 1620.0,
            "existing_holding_qty": 0,
            "existing_sector_value": 0.0,
            "sector": "IT",
        }
        config = {"configurable": {"settings": settings}}

        updates = await risk_guard_node(state, config)  # type: ignore[arg-type]
        assert updates["status"] == "PENDING_APPROVAL"

        rows = _fetch_rows(db_path, "SELECT tradingsymbol, stage FROM gtt_proposals")
        assert rows == [{"tradingsymbol": "INFY", "stage": 1}]

    @pytest.mark.asyncio
    async def test_rejected_validation_records_no_proposal(self, tmp_path: Path) -> None:
        """Rejections must never touch gtt_proposals (record after success only)."""
        db_path = tmp_path / "proposal_rej.db"
        log_path = tmp_path / "proposal_rej.jsonl"
        settings = Settings(dry_run=True, db_path=db_path, audit_log_path=log_path)

        state: dict[str, object] = {
            "symbol": "INFY",
            "stage": 1,
            "cmp": 1550.0,
            "atr": 32.0,
            "portfolio_capital": 1000000.0,
            "available_cash": 1000000.0,
            "lower_circuit": 1300.0,
            "upper_circuit": 1800.0,
            "buy_trigger": 1460.0,
            "target_trigger": 1620.0,
            "sector": "Information Technology",
            "existing_sector_value": 900000.0,  # already over the 25% sector cap
        }
        config = {"configurable": {"settings": settings}}

        updates = await risk_guard_node(state, config)  # type: ignore[arg-type]
        assert updates["status"] == "REJECTED_BY_RISK_GUARD"

        rows = _fetch_rows(db_path, "SELECT * FROM gtt_proposals")
        assert rows == []
        assert RejectionReason.SECTOR_CAP_EXCEEDED in updates["validation_result"].rejection_reasons
