"""Durable SQLite trade and cache ledger for positional CNC investing.

Manages:
1. positions_ledger: Track filled CNC positions, entry dates/prices, STCG/LTCG holding period, stop-loss and targets.
2. gtt_audit_log: Log all GTT orders, triggers, modifications and deletions with strict integer trigger_id.
3. pending_buy_commits: Cash reservations for active Stage 1 Buy GTTs so cash is not double-allocated.
4. screener_cache: Quarterly-cached Screener.in fundamental ratios (30-90 day TTL).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import structlog

logger = structlog.get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")


def _parse_utc_datetime(value: str | datetime) -> datetime:
    """Parse an ISO timestamp string or datetime into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    else:
        normalized = str(value).strip()
        if normalized.endswith(("Z", "z")):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalize_stage(stage: int | str) -> int:
    """Normalize stage identifiers (1/'STAGE_1_BUY_DIP' -> 1, 2/'STAGE_2_SELL_OCO' -> 2)."""
    if isinstance(stage, bool):
        raise ValueError(f"Invalid stage: {stage!r}")
    if isinstance(stage, int):
        return stage
    cleaned = str(stage).strip().upper()
    if cleaned in ("1", "STAGE_1", "STAGE_1_BUY_DIP"):
        return 1
    if cleaned in ("2", "STAGE_2", "STAGE_2_SELL_OCO"):
        return 2
    return int(cleaned)


class SQLiteLedger:
    """Thread-safe SQLite database manager for trade state and caches."""

    def __init__(
        self,
        db_path: str | Path = "data/copilot.db",
        audit_logger: Any | None = None,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path)
        self.audit_logger = audit_logger
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        self._init_db()

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Provide a transactional SQLite connection."""
        if self._is_memory and self._memory_conn is not None:
            conn = self._memory_conn
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 60000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create tables if they do not exist."""
        with self._get_connection() as conn:
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS positions_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tradingsymbol TEXT NOT NULL,
                    isin TEXT,
                    entry_date TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    quantity INTEGER NOT NULL,
                    current_stop_loss REAL NOT NULL,
                    target_price REAL NOT NULL,
                    thesis TEXT,
                    stage TEXT NOT NULL DEFAULT 'STAGE_1_PENDING',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_positions_symbol
                ON positions_ledger (tradingsymbol);

                CREATE TABLE IF NOT EXISTS gtt_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trigger_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    tradingsymbol TEXT NOT NULL,
                    trigger_price REAL NOT NULL,
                    limit_price REAL NOT NULL,
                    quantity INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    request_payload TEXT,
                    response_payload TEXT,
                    timestamp TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_gtt_trigger_id
                ON gtt_audit_log (trigger_id);

                CREATE TABLE IF NOT EXISTS pending_buy_commits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tradingsymbol TEXT NOT NULL,
                    allocated_cash REAL NOT NULL,
                    trigger_id INTEGER,
                    sector TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                );

                CREATE TABLE IF NOT EXISTS screener_cache (
                    symbol TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    ttl_days INTEGER NOT NULL DEFAULT 60
                );

                CREATE TABLE IF NOT EXISTS gtt_idempotency_keys (
                    idempotency_key TEXT PRIMARY KEY,
                    tradingsymbol TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    trigger_id INTEGER,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gtt_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tradingsymbol TEXT NOT NULL,
                    stage INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_gtt_proposals_sym_stage
                ON gtt_proposals (tradingsymbol, stage, created_at);
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(pending_buy_commits)").fetchall()
            }
            if "sector" not in cols:
                conn.execute("ALTER TABLE pending_buy_commits ADD COLUMN sector TEXT")
        logger.info("sqlite_ledger_initialized", db_path=str(self.db_path))

    # --- positions_ledger methods ---

    def record_position(
        self,
        tradingsymbol: str,
        entry_price: float,
        quantity: int,
        current_stop_loss: float,
        target_price: float,
        isin: str | None = None,
        entry_date: str | None = None,
        thesis: str | None = None,
        stage: str = "STAGE_2_ARMED",
    ) -> int:
        """Record or create a position in the ledger."""
        now = datetime.now(UTC).isoformat()
        edate = entry_date or datetime.now(IST).strftime("%Y-%m-%d")

        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO positions_ledger (
                    tradingsymbol, isin, entry_date, entry_price, quantity,
                    current_stop_loss, target_price, thesis, stage,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tradingsymbol.upper(),
                    isin,
                    edate,
                    float(entry_price),
                    int(quantity),
                    float(current_stop_loss),
                    float(target_price),
                    thesis,
                    stage,
                    now,
                    now,
                ),
            )
            return cursor.lastrowid  # type: ignore

    def get_open_positions(self) -> list[dict[str, Any]]:
        """Fetch all active / armed positions."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM positions_ledger
                WHERE stage != 'CLOSED'
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def update_position_stop(self, position_id: int, new_stop_loss: float) -> bool:
        """Update the trailing or initial stop-loss of a position."""
        now = datetime.now(UTC).isoformat()
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE positions_ledger
                SET current_stop_loss = ?, updated_at = ?
                WHERE id = ?
                """,
                (float(new_stop_loss), now, position_id),
            )
            return cursor.rowcount > 0

    def close_position(self, position_id: int) -> bool:
        """Mark a position as closed."""
        now = datetime.now(UTC).isoformat()
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE positions_ledger SET stage = 'CLOSED', updated_at = ? WHERE id = ?",
                (now, position_id),
            )
            return cursor.rowcount > 0

    # --- gtt_audit_log methods ---

    def log_gtt_action(
        self,
        trigger_id: int,
        action: str,
        stage: int,
        tradingsymbol: str,
        trigger_price: float,
        limit_price: float,
        quantity: int,
        status: str,
        request_payload: dict[str, Any] | None = None,
        response_payload: dict[str, Any] | None = None,
    ) -> int:
        """Record a GTT operation with strictly enforced integer trigger_id."""
        if isinstance(trigger_id, bool):
            raise ValueError(
                f"trigger_id must be strictly an integer (not bool), got {trigger_id!r}"
            )
        if not isinstance(trigger_id, int):
            try:
                trigger_id = int(trigger_id)
            except (ValueError, TypeError) as e:
                raise ValueError(f"trigger_id must be strictly an integer, got {trigger_id!r}") from e

        now = datetime.now(UTC).isoformat()
        req_json = json.dumps(request_payload) if request_payload else None
        res_json = json.dumps(response_payload) if response_payload else None

        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO gtt_audit_log (
                    trigger_id, action, stage, tradingsymbol,
                    trigger_price, limit_price, quantity, status,
                    request_payload, response_payload, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trigger_id,
                    action.upper(),
                    int(stage),
                    tradingsymbol.upper(),
                    float(trigger_price),
                    float(limit_price),
                    int(quantity),
                    status.upper(),
                    req_json,
                    res_json,
                    now,
                ),
            )
            row_id = cursor.lastrowid  # type: ignore

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                event_type=f"GTT_{action.upper()}",
                tradingsymbol=tradingsymbol,
                action=action,
                stage=int(stage),
                dry_run="DRY_RUN" in status.upper(),
                trigger_id=trigger_id,
                details={
                    "status": status.upper(),
                    "trigger_price": float(trigger_price),
                    "limit_price": float(limit_price),
                    "quantity": int(quantity),
                },
            )

        return row_id

    def get_gtt_audit_history(self, tradingsymbol: str | None = None) -> list[dict[str, Any]]:
        """Retrieve GTT audit logs optionally filtered by symbol."""
        with self._get_connection() as conn:
            if tradingsymbol:
                rows = conn.execute(
                    "SELECT * FROM gtt_audit_log WHERE tradingsymbol = ? ORDER BY id DESC",
                    (tradingsymbol.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM gtt_audit_log ORDER BY id DESC").fetchall()
            return [dict(row) for row in rows]

    # --- pending_buy_commits methods (cash reservation) ---

    def commit_pending_buy_cash(
        self,
        tradingsymbol: str,
        allocated_cash: float,
        trigger_id: int | None = None,
        expires_at: str | None = None,
        sector: str | None = None,
    ) -> int:
        """Reserve cash for an active Stage 1 Buy GTT."""
        now = datetime.now(UTC).isoformat()
        normalized_expires = (
            _parse_utc_datetime(expires_at).isoformat() if expires_at is not None else None
        )
        clean_sector = sector.strip() if isinstance(sector, str) and sector.strip() else None
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO pending_buy_commits (
                    tradingsymbol, allocated_cash, trigger_id, sector, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tradingsymbol.upper(),
                    float(allocated_cash),
                    trigger_id,
                    clean_sector,
                    now,
                    normalized_expires,
                ),
            )
            return cursor.lastrowid  # type: ignore

    @staticmethod
    def _is_commit_active(expires_at: str | None, now_dt: datetime) -> bool:
        if not expires_at:
            return True
        try:
            return _parse_utc_datetime(expires_at) > now_dt
        except ValueError:
            return False

    def get_total_pending_buy_cash(self, now_iso: str | None = None) -> float:
        """Calculate total cash currently reserved for active (unexpired) Buy GTTs."""
        now_dt = _parse_utc_datetime(now_iso) if now_iso is not None else datetime.now(UTC)
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT allocated_cash, expires_at FROM pending_buy_commits"
            ).fetchall()
            return sum(
                float(row["allocated_cash"])
                for row in rows
                if self._is_commit_active(row["expires_at"], now_dt)
            )

    def get_pending_buy_commits(
        self,
        tradingsymbol: str | None = None,
        active_only: bool = True,
        now_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve list of pending buy commitments (filtering expired by default)."""
        now_dt = _parse_utc_datetime(now_iso) if now_iso is not None else datetime.now(UTC)
        with self._get_connection() as conn:
            if tradingsymbol:
                rows = conn.execute(
                    "SELECT * FROM pending_buy_commits WHERE tradingsymbol = ? ORDER BY id DESC",
                    (tradingsymbol.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM pending_buy_commits ORDER BY id DESC").fetchall()
            results = [dict(row) for row in rows]
            if not active_only:
                return results
            return [r for r in results if self._is_commit_active(r.get("expires_at"), now_dt)]

    def purge_expired_pending_buy_commits(self, now_iso: str | None = None) -> int:
        """Delete expired rows from pending_buy_commits and return deleted row count."""
        now_dt = _parse_utc_datetime(now_iso) if now_iso is not None else datetime.now(UTC)
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT id, expires_at FROM pending_buy_commits WHERE expires_at IS NOT NULL"
            ).fetchall()
            expired_ids = [
                row["id"]
                for row in rows
                if not self._is_commit_active(row["expires_at"], now_dt)
            ]
            if not expired_ids:
                return 0
            placeholders = ",".join("?" for _ in expired_ids)
            cursor = conn.execute(
                f"DELETE FROM pending_buy_commits WHERE id IN ({placeholders})",
                expired_ids,
            )
            return cursor.rowcount

    def release_pending_buy_cash(
        self,
        commit_id: int | None = None,
        trigger_id: int | None = None,
        tradingsymbol: str | None = None,
    ) -> int:
        """Release reserved cash when a Buy GTT is filled or cancelled."""
        with self._get_connection() as conn:
            if commit_id is not None:
                cursor = conn.execute("DELETE FROM pending_buy_commits WHERE id = ?", (commit_id,))
            elif trigger_id is not None:
                cursor = conn.execute("DELETE FROM pending_buy_commits WHERE trigger_id = ?", (trigger_id,))
            elif tradingsymbol is not None:
                cursor = conn.execute("DELETE FROM pending_buy_commits WHERE tradingsymbol = ?", (tradingsymbol.upper(),))
            else:
                return 0
            return cursor.rowcount

    # --- gtt_proposals & gtt_idempotency_keys methods ---

    def record_gtt_proposal(
        self,
        symbol: str,
        stage: int | str,
        now_iso: str | None = None,
    ) -> int:
        """Record a validated GTT proposal timestamp for duplicate suppression."""
        sym = symbol.strip().upper()
        stage_int = _normalize_stage(stage)
        ts = (
            _parse_utc_datetime(now_iso).isoformat()
            if now_iso is not None
            else datetime.now(UTC).isoformat()
        )
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO gtt_proposals (tradingsymbol, stage, created_at) VALUES (?, ?, ?)",
                (sym, stage_int, ts),
            )
            return cursor.lastrowid  # type: ignore

    def has_recent_gtt_proposal(
        self,
        symbol: str,
        stage: int | str,
        window_seconds: int = 30,
        now_iso: str | None = None,
    ) -> bool:
        """Return True if symbol+stage has a proposal or non-rejected GTT action within window_seconds."""
        if window_seconds <= 0:
            return False
        sym = symbol.strip().upper()
        stage_int = _normalize_stage(stage)
        now_dt = _parse_utc_datetime(now_iso) if now_iso is not None else datetime.now(UTC)

        with self._get_connection() as conn:
            prop_row = conn.execute(
                """
                SELECT created_at FROM gtt_proposals
                WHERE tradingsymbol = ? AND stage = ?
                ORDER BY id DESC LIMIT 1
                """,
                (sym, stage_int),
            ).fetchone()

            audit_row = conn.execute(
                """
                SELECT timestamp FROM gtt_audit_log
                WHERE tradingsymbol = ? AND stage = ?
                  AND action NOT IN ('DELETE', 'REJECT')
                  AND status NOT IN ('REJECTED_BY_USER', 'DELETED', 'DRY_RUN_DELETED')
                ORDER BY id DESC LIMIT 1
                """,
                (sym, stage_int),
            ).fetchone()

        for candidate in (
            prop_row["created_at"] if prop_row else None,
            audit_row["timestamp"] if audit_row else None,
        ):
            if candidate is None:
                continue
            try:
                ts = _parse_utc_datetime(candidate)
            except ValueError:
                continue
            elapsed = (now_dt - ts).total_seconds()
            if 0 <= elapsed < window_seconds:
                return True
        return False

    def has_executed_idempotency_key(self, key: str) -> bool:
        """Check whether an idempotency key has already been recorded."""
        return self.get_idempotency_record(key) is not None

    def get_idempotency_record(self, key: str) -> dict[str, Any] | None:
        """Fetch an idempotency record by key, or None if not present."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM gtt_idempotency_keys WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            return dict(row) if row else None

    def record_idempotency_key(
        self,
        key: str,
        tradingsymbol: str,
        stage: int | str,
        trigger_id: int | None = None,
        status: str = "EXECUTED",
    ) -> None:
        """Persist an executed idempotency key so graph retries never duplicate orders."""
        stage_int = _normalize_stage(stage)
        now = datetime.now(UTC).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO gtt_idempotency_keys (
                    idempotency_key, tradingsymbol, stage, trigger_id, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    tradingsymbol = excluded.tradingsymbol,
                    stage = excluded.stage,
                    trigger_id = excluded.trigger_id,
                    status = excluded.status
                """,
                (
                    key,
                    tradingsymbol.strip().upper(),
                    stage_int,
                    int(trigger_id) if trigger_id is not None else None,
                    status.upper(),
                    now,
                ),
            )

    # --- screener_cache methods ---

    def get_screener_cache(self, symbol: str) -> dict[str, Any] | None:
        """Get cached Screener data if not expired."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT data_json, fetched_at, ttl_days FROM screener_cache WHERE symbol = ?",
                (symbol.upper(),),
            ).fetchone()
            if not row:
                return None

            try:
                fetched_at = _parse_utc_datetime(row["fetched_at"])
            except ValueError:
                logger.warning("screener_cache_invalid_timestamp", symbol=symbol)
                return None

            age_days = (datetime.now(UTC) - fetched_at).total_seconds() / 86400.0
            if age_days > row["ttl_days"]:
                logger.info("screener_cache_expired", symbol=symbol, age_days=round(age_days, 1))
                return None

            try:
                return json.loads(row["data_json"])
            except json.JSONDecodeError:
                return None

    def set_screener_cache(self, symbol: str, data: dict[str, Any], ttl_days: int = 60) -> None:
        """Store Screener.in fundamentals in cache with quarterly TTL."""
        now = datetime.now(UTC).isoformat()
        data_json = json.dumps(data)
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO screener_cache (symbol, data_json, fetched_at, ttl_days)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    data_json = excluded.data_json,
                    fetched_at = excluded.fetched_at,
                    ttl_days = excluded.ttl_days
                """,
                (symbol.upper(), data_json, now, int(ttl_days)),
            )
