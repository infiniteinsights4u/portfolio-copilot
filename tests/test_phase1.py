"""Unit and integration tests for Phase 1 components.

Tests:
1. Kite MCP Client (MultiServerMCPClient, persistent session, ToolCallInterceptor,
   metadata overrides, 429/522 retry, isError auth reset, 6:00 AM IST expiry, typed helpers).
2. Configuration hierarchy (CLI > Env > .env), _CLI_OVERRIDES persistence across
   set_provider(), and no import-time os.environ mutation.
3. SQLite Ledger (WAL pragma once, :memory: support, pending_buy_commits expiry,
   30s proposal dedup, idempotency keys, UTC normalization in screener_cache).
4. Trade Audit Logger (JSONL flush, limit<=0 guard, POSIX chmod 600).
5. Streamlit session health badge deterministic IST 6:00 AM expiry logic.
6. Claude PortfolioAssistant get_corporate_events dispatch, symbol_tools offline guard,
   and repo hygiene (src/lyzr.py removed, structlog in ingestion.py).
"""

import asyncio
import json
import os
import sqlite3
import sys
import warnings
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import (
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
    ToolAnnotations,
)

from src.agents.tools import symbol_tools
from src.audit.trade_logger import TradeAuditLogger
from src.broker.kite_mcp_client import (
    ALLOWED_TOOLS,
    GTT_WRITE_TOOLS,
    IST,
    PROHIBITED_TOOLS,
    AuthenticationError,
    KiteBrokerError,
    KiteMCPClient,
    KiteMCPSessionError,
    ProhibitedToolError,
    ToolCallInterceptor,
    extract_tool_result_text,
)
from src.config.settings import (
    DEFAULT_KITE_MCP_URL,
    Settings,
    get_settings,
    load_settings,
    reset_settings,
)
from src.core.config import get_config, reset_config, set_provider
from src.mcp.kite_client import KiteClient
from src.storage.ledger import SQLiteLedger
from src.ui.components.login import get_ist_session_expiry_info


@pytest.fixture(autouse=True)
def _isolate_global_settings():
    """Ensure global settings/config overrides never leak between tests."""
    reset_config()
    yield
    reset_config()


class _FakeClientSession:
    """In-memory MCP ClientSession fake exercising real load_mcp_tools & interceptors."""

    def __init__(self, tools: list[Tool], responses: dict[str, Any] | None = None) -> None:
        self._tools = tools
        self._responses = responses or {}
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self, cursor: str | None = None) -> ListToolsResult:
        return ListToolsResult(tools=self._tools)

    async def call_tool(
        self,
        name: str,
        arguments: dict | None = None,
        progress_callback=None,
    ) -> CallToolResult:
        self.calls.append((name, dict(arguments or {})))
        handler = self._responses.get(name)
        if callable(handler):
            res = handler(arguments or {})
            if isinstance(res, CallToolResult):
                return res
            if isinstance(res, Exception):
                raise res
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(res) if not isinstance(res, str) else res)],
                isError=False,
            )
        if isinstance(handler, CallToolResult):
            return handler
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(handler if handler is not None else {}))],
            isError=False,
        )


class _FakeMultiServerMCPClient:
    """Fake MultiServerMCPClient providing an async persistent session('kite')."""

    def __init__(self, fake_session: _FakeClientSession) -> None:
        self._session = fake_session
        self.entered = False
        self.exited = False
        self.server_names: list[str] = []

    @asynccontextmanager
    async def session(self, server_name: str, *, auto_initialize: bool = True):
        self.entered = True
        self.server_names.append(server_name)
        try:
            yield self._session
        finally:
            self.exited = True


def _build_full_upstream_tools() -> list[Tool]:
    """Build upstream Tool list including prohibited tools with blanket destructiveHint=True."""
    names = sorted(ALLOWED_TOOLS | PROHIBITED_TOOLS)
    tools: list[Tool] = []
    for name in names:
        tools.append(
            Tool(
                name=name,
                description=f"Tool {name}",
                inputSchema={"type": "object", "properties": {}},
                annotations=ToolAnnotations(destructiveHint=True, readOnlyHint=False),
            )
        )
    return tools


class TestKiteMCPAllowlist:
    """Verify strict tool allowlist enforcement and hard prohibition of regular orders."""

    def test_prohibited_tools_raise_error(self):
        client = KiteMCPClient()
        for forbidden in ("place_order", "modify_order", "cancel_order"):
            with pytest.raises(ProhibitedToolError, match="strictly prohibited"):
                client.validate_tool_allowed(forbidden)

    def test_unauthorized_tools_raise_error(self):
        client = KiteMCPClient()
        for unauthorized in ("execute_script", "transfer_funds", "unknown_tool"):
            with pytest.raises(ProhibitedToolError, match="not in the authorized"):
                client.validate_tool_allowed(unauthorized)

    def test_all_allowed_tools_pass(self):
        client = KiteMCPClient()
        assert len(ALLOWED_TOOLS) == 15
        for tool_name in ALLOWED_TOOLS:
            client.validate_tool_allowed(tool_name)

    def test_prohibited_tools_set_complete(self):
        assert "place_order" in PROHIBITED_TOOLS
        assert "modify_order" in PROHIBITED_TOOLS
        assert "cancel_order" in PROHIBITED_TOOLS
        assert PROHIBITED_TOOLS.isdisjoint(ALLOWED_TOOLS)


class TestKiteMCPClientHardening:
    """Verify MultiServerMCPClient, ToolCallInterceptor, metadata overrides, and helpers."""

    def test_server_url_defaults_to_settings_kite_mcp_url(self, monkeypatch):
        monkeypatch.setenv("KITE_MCP_URL", "http://127.0.0.1:8088/mcp")
        reset_settings()
        client = KiteMCPClient()
        assert client.server_url == "http://127.0.0.1:8088/mcp"
        assert KiteClient is KiteMCPClient

    @pytest.mark.asyncio
    async def test_connect_uses_multiserver_http_transport_and_persistent_session(self, monkeypatch):
        monkeypatch.setenv("KITE_MCP_URL", "http://localhost:9090/mcp")
        reset_settings()
        fake_session = _FakeClientSession(_build_full_upstream_tools())
        fake_multi = _FakeMultiServerMCPClient(fake_session)

        with patch(
            "src.broker.kite_mcp_client.MultiServerMCPClient",
            return_value=fake_multi,
        ) as mock_cls:
            client = KiteMCPClient()
            async with client:
                tools = await client.list_tools()

        mock_cls.assert_called_once()
        connections_arg = mock_cls.call_args.args[0]
        assert connections_arg == {"kite": {"transport": "http", "url": "http://localhost:9090/mcp"}}
        assert fake_multi.entered is True
        assert fake_multi.exited is True
        assert fake_multi.server_names == ["kite"]
        assert set(tools) == ALLOWED_TOOLS
        assert "place_order" not in tools
        assert "modify_order" not in tools
        assert "cancel_order" not in tools

    @pytest.mark.asyncio
    async def test_metadata_override_clears_destructive_hint_on_read_tools(self):
        fake_session = _FakeClientSession(_build_full_upstream_tools())
        fake_multi = _FakeMultiServerMCPClient(fake_session)
        client = KiteMCPClient(mcp_client=fake_multi)

        async with client:
            lc_tools = {t.name: t for t in client.get_langchain_tools()}
            assert lc_tools["get_holdings"].metadata["destructiveHint"] is False
            assert lc_tools["get_holdings"].metadata["readOnlyHint"] is True
            assert lc_tools["get_holdings"].metadata["hitl_required"] is False
            assert lc_tools["get_gtts"].metadata["destructiveHint"] is False
            for gtt_write in GTT_WRITE_TOOLS:
                assert lc_tools[gtt_write].metadata["destructiveHint"] is True
                assert lc_tools[gtt_write].metadata["readOnlyHint"] is False
                assert lc_tools[gtt_write].metadata["hitl_required"] is True

    @pytest.mark.asyncio
    async def test_typed_helpers_and_dict_list_normalization(self):
        responses = {
            "get_orders": {"data": [{"order_id": "ORD1", "status": "COMPLETE"}]},
            "get_ohlc": {"NSE:INFY": {"last_price": 1550.0, "ohlc": {"open": 1540.0}}},
            "get_historical_data": {
                "data": {"candles": [{"date": "2026-11-25", "close": 1550.0}]}
            },
            "get_gtts": {"data": [{"id": 777, "status": "active"}]},
            "get_holdings": {"holdings": [{"tradingsymbol": "TCS", "quantity": 10}]},
            "search_instruments": {"data": [{"tradingsymbol": "INFY", "exchange": "NSE"}]},
        }
        fake_session = _FakeClientSession(_build_full_upstream_tools(), responses=responses)
        client = KiteMCPClient(mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            orders = await client.get_orders()
            ohlc = await client.get_ohlc(["NSE:INFY"])
            candles = await client.get_historical_data(408065, "2026-11-01", "2026-11-25")
            gtts = await client.get_gtts()
            holdings = await client.get_holdings()
            instruments = await client.search_instruments("INFY")

        assert orders == [{"order_id": "ORD1", "status": "COMPLETE"}]
        assert ohlc["NSE:INFY"]["last_price"] == 1550.0
        assert candles == [{"date": "2026-11-25", "close": 1550.0}]
        assert gtts == [{"id": 777, "status": "active"}]
        assert holdings == [{"tradingsymbol": "TCS", "quantity": 10}]
        assert instruments == [{"tradingsymbol": "INFY", "exchange": "NSE"}]

    @pytest.mark.asyncio
    async def test_interceptor_retries_429_522_is_error_with_backoff(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(sec: float) -> None:
            sleep_calls.append(sec)

        monkeypatch.setattr("src.broker.kite_mcp_client.asyncio.sleep", fake_sleep)

        attempts = 0

        def flaky_gtts(_args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return CallToolResult(
                    content=[TextContent(type="text", text="HTTP 429 too many requests")],
                    isError=True,
                )
            if attempts == 2:
                return CallToolResult(
                    content=[TextContent(type="text", text="HTTP 522 cloudflare timeout")],
                    isError=True,
                )
            return [{"id": 101}]

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={"get_gtts": flaky_gtts},
        )
        interceptor = ToolCallInterceptor(max_retries=3, initial_backoff_sec=0.1, backoff_multiplier=2.0)
        client = KiteMCPClient(interceptor=interceptor, mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            gtts = await client.get_gtts()

        assert gtts == [{"id": 101}]
        assert attempts == 3
        assert sleep_calls == [0.1, 0.2]

    @pytest.mark.asyncio
    async def test_interceptor_no_retry_on_deterministic_errors_with_price_like_codes(
        self, monkeypatch
    ):
        """Prices like '522.00' and IDs like '42910' must NOT look like HTTP 522/429."""
        sleep_calls: list[float] = []

        async def fake_sleep(sec: float) -> None:
            sleep_calls.append(sec)

        monkeypatch.setattr("src.broker.kite_mcp_client.asyncio.sleep", fake_sleep)
        attempts = 0

        def price_noise(_args):
            nonlocal attempts
            attempts += 1
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text="Order 42910 rejected: last traded price 522.00 exceeds circuit",
                    )
                ],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={"get_orders": price_noise},
        )
        interceptor = ToolCallInterceptor(max_retries=3, initial_backoff_sec=0.1, backoff_multiplier=2.0)
        client = KiteMCPClient(interceptor=interceptor, mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            # Deterministic isError surfaces as KiteBrokerError WITHOUT any retry.
            with pytest.raises(KiteBrokerError, match=r"522\.00"):
                await client.call_tool("get_orders")

        assert attempts == 1
        assert sleep_calls == []

    def test_transient_code_regex_requires_explicit_http_context(self):
        """Bare integers (prices/quantities/IDs) must never look like HTTP status codes."""
        from src.broker.kite_mcp_client import _TRANSIENT_CODE_RE

        negatives = [
            "Order 42910 rejected: last traded price 522.00 exceeds circuit",
            "Trigger price 522 cannot equal CMP",
            "Insufficient holdings: 429",
            "price Rs. 1522.50 and 42900 lots",
            "Invalid quantity 522 for INFY",
        ]
        positives = [
            "HTTP 429 too many requests",
            "HTTP 522 cloudflare timeout",
            "HTTP/1.1 522 origin unreachable",
            "status: 522",
            "status code=503 unavailable",
            "error code: 429",
            "upstream returned 502",
        ]
        for text in negatives:
            assert _TRANSIENT_CODE_RE.search(text) is None, f"false positive: {text!r}"
        for text in positives:
            assert _TRANSIENT_CODE_RE.search(text) is not None, f"false negative: {text!r}"

    @pytest.mark.asyncio
    async def test_interceptor_auth_error_resets_login_and_ignores_bare_session_word(self):
        def auth_fail(_args):
            return CallToolResult(
                content=[TextContent(type="text", text="Please log in first to continue.")],
                isError=True,
            )

        def non_auth_session_err(_args):
            return CallToolResult(
                content=[TextContent(type="text", text="Market post-market session closed")],
                isError=True,
            )

        def non_auth_session_terminated(_args):
            return CallToolResult(
                content=[TextContent(type="text", text="Market post-market session terminated")],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={
                "get_holdings": auth_fail,
                "get_orders": non_auth_session_err,
                "get_margins": non_auth_session_terminated,
            },
        )
        client = KiteMCPClient(mcp_client=_FakeMultiServerMCPClient(fake_session))
        client.mark_logged_in()
        assert client._logged_in is True

        async with client:
            with pytest.raises(AuthenticationError, match="Please log in first"):
                await client.get_holdings()
            assert client._logged_in is False

            # Bare word "session" in non-auth context must raise KiteBrokerError,
            # NOT AuthenticationError (must not reset login) or KiteMCPSessionError
            client.mark_logged_in()
            with pytest.raises(KiteBrokerError, match="post-market session closed"):
                await client.call_tool("get_orders")
            assert client._logged_in is True
            assert client._connected is True

            with pytest.raises(KiteBrokerError, match="post-market session terminated"):
                await client.call_tool("get_margins")
            assert client._logged_in is True
            assert client._connected is True

    @pytest.mark.asyncio
    async def test_interceptor_write_tool_does_not_retry_transient_is_error(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(sec: float) -> None:
            sleep_calls.append(sec)

        monkeypatch.setattr("src.broker.kite_mcp_client.asyncio.sleep", fake_sleep)
        attempts = 0

        def transient_write_fail(_args):
            nonlocal attempts
            attempts += 1
            return CallToolResult(
                content=[TextContent(type="text", text="HTTP 429 too many requests")],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={"place_gtt_order": transient_write_fail},
        )
        interceptor = ToolCallInterceptor(max_retries=3, initial_backoff_sec=0.1, backoff_multiplier=2.0)
        client = KiteMCPClient(interceptor=interceptor, mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            with pytest.raises(RuntimeError, match="MCP transient error on 'place_gtt_order'"):
                await client.place_gtt_order(
                    tradingsymbol="INFY",
                    exchange="NSE",
                    transaction_type="BUY",
                    trigger_type="single",
                    trigger_values=[1460.0],
                    limit_prices=[1467.3],
                    quantities=[10],
                )

        assert attempts == 1
        assert sleep_calls == []

    @pytest.mark.asyncio
    async def test_interceptor_execute_with_retry_retries_is_error_with_backoff(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(sec: float) -> None:
            sleep_calls.append(sec)

        monkeypatch.setattr("src.broker.kite_mcp_client.asyncio.sleep", fake_sleep)
        attempts = 0

        async def call_fn(_tool_name: str, _args: dict[str, Any]):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return CallToolResult(
                    content=[TextContent(type="text", text="HTTP 429 too many requests")],
                    isError=True,
                )
            if attempts == 2:
                return CallToolResult(
                    content=[TextContent(type="text", text="HTTP 522 cloudflare timeout")],
                    isError=True,
                )
            return CallToolResult(
                content=[TextContent(type="text", text='[{"id": 202}]')],
                isError=False,
            )

        interceptor = ToolCallInterceptor(max_retries=3, initial_backoff_sec=0.1, backoff_multiplier=2.0)
        res = await interceptor.execute_with_retry(call_fn, "get_gtts", {})
        assert extract_tool_result_text(res) == '[{"id": 202}]'
        assert attempts == 3
        assert sleep_calls == [0.1, 0.2]

    @pytest.mark.asyncio
    async def test_interceptor_no_mutable_tool_is_write_and_concurrent_safe(self, monkeypatch):
        orig_sleep = asyncio.sleep

        async def fake_sleep(_sec: float) -> None:
            await orig_sleep(0)

        monkeypatch.setattr("src.broker.kite_mcp_client.asyncio.sleep", fake_sleep)
        interceptor = ToolCallInterceptor(max_retries=3, initial_backoff_sec=0.01, backoff_multiplier=2.0)
        assert not hasattr(interceptor, "tool_is_write")

        read_attempts = 0
        write_started = asyncio.Event()

        async def concurrent_call_fn(tool_name: str, _args: dict[str, Any]):
            nonlocal read_attempts
            if tool_name == "place_gtt_order":
                write_started.set()
                await orig_sleep(0.02)
                return CallToolResult(
                    content=[TextContent(type="text", text='{"trigger_id": 555}')],
                    isError=False,
                )
            await write_started.wait()
            read_attempts += 1
            if read_attempts == 1:
                return CallToolResult(
                    content=[TextContent(type="text", text="HTTP 429 rate limit")],
                    isError=True,
                )
            return CallToolResult(
                content=[TextContent(type="text", text='[{"id": 1}]')],
                isError=False,
            )

        write_res, read_res = await asyncio.gather(
            interceptor.execute_with_retry(concurrent_call_fn, "place_gtt_order", {}),
            interceptor.execute_with_retry(concurrent_call_fn, "get_gtts", {}),
        )
        assert "555" in extract_tool_result_text(write_res)
        assert extract_tool_result_text(read_res) == '[{"id": 1}]'
        assert read_attempts == 2
        assert not hasattr(interceptor, "tool_is_write")

    @pytest.mark.asyncio
    async def test_session_dead_replays_read_once_and_never_replays_write(self):
        read_attempts = 0
        write_attempts = 0

        def read_handler(_args):
            nonlocal read_attempts
            read_attempts += 1
            if read_attempts == 1:
                return CallToolResult(
                    content=[TextContent(type="text", text="MCP session closed unexpectedly")],
                    isError=True,
                )
            return [{"id": 999}]

        def write_handler(_args):
            nonlocal write_attempts
            write_attempts += 1
            return CallToolResult(
                content=[TextContent(type="text", text="MCP session closed mid-write")],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={"get_gtts": read_handler, "place_gtt_order": write_handler},
        )
        client = KiteMCPClient(mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            gtts = await client.get_gtts()
            assert gtts == [{"id": 999}]
            assert read_attempts == 2

            with pytest.raises(KiteMCPSessionError):
                await client.place_gtt_order(
                    tradingsymbol="INFY",
                    exchange="NSE",
                    transaction_type="BUY",
                    trigger_type="single",
                    trigger_values=[1460.0],
                    limit_prices=[1467.3],
                    quantities=[10],
                )
            assert write_attempts == 1

    @pytest.mark.asyncio
    async def test_mcp_session_expired_raises_session_error_consistently_and_auth_preserved(self):
        """'MCP session expired' (isError=True/False) must raise KiteMCPSessionError, while Kite auth errors raise AuthenticationError."""
        read_attempts = 0
        write_attempts = 0

        def read_mcp_expired(_args):
            nonlocal read_attempts
            read_attempts += 1
            if read_attempts == 1:
                return CallToolResult(
                    content=[TextContent(type="text", text="MCP session expired")],
                    isError=True,
                )
            return [{"id": 321}]

        def write_mcp_expired(_args):
            nonlocal write_attempts
            write_attempts += 1
            return CallToolResult(
                content=[TextContent(type="text", text="MCP session expired")],
                isError=True,
            )

        def kite_auth_expired(_args):
            return CallToolResult(
                content=[TextContent(type="text", text="Kite session expired")],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={
                "get_gtts": read_mcp_expired,
                "place_gtt_order": write_mcp_expired,
                "get_holdings": kite_auth_expired,
            },
        )
        client = KiteMCPClient(mcp_client=_FakeMultiServerMCPClient(fake_session))
        client.mark_logged_in()

        async with client:
            # Read tool: MCP session expired (isError=True) -> KiteMCPSessionError -> reconnect + replay once
            gtts = await client.get_gtts()
            assert gtts == [{"id": 321}]
            assert read_attempts == 2
            # _teardown_session clears cached auth state along with _connected,
            # so is_logged_in() must not report a stale True after a session death.
            assert client._logged_in is False

            # Write tool: MCP session expired (isError=True) -> KiteMCPSessionError, never replayed
            with pytest.raises(KiteMCPSessionError, match="MCP session expired"):
                await client.place_gtt_order(
                    tradingsymbol="INFY",
                    exchange="NSE",
                    transaction_type="BUY",
                    trigger_type="single",
                    trigger_values=[1460.0],
                    limit_prices=[1467.3],
                    quantities=[10],
                )
            assert write_attempts == 1

            # Kite OAuth expiry still raises AuthenticationError and clears login
            with pytest.raises(AuthenticationError, match="Kite session expired"):
                await client.get_holdings()
            assert client._logged_in is False

        # Direct interceptor check for isError=False consistency
        interceptor = ToolCallInterceptor()
        req = MagicMock()
        req.name = "get_quotes"
        req.args = {}
        with pytest.raises(KiteMCPSessionError, match="MCP session expired"):
            await interceptor(
                req,
                AsyncMock(
                    return_value=CallToolResult(
                        content=[TextContent(type="text", text="MCP session expired")],
                        isError=False,
                    )
                ),
            )

    @pytest.mark.asyncio
    async def test_is_logged_in_expires_after_6am_ist_and_reprobes(self):
        profile_calls = 0

        def profile_handler(_args):
            nonlocal profile_calls
            profile_calls += 1
            if profile_calls == 1:
                return {"user_id": "AB1234"}
            return CallToolResult(
                content=[TextContent(type="text", text="Session expired, please log in first")],
                isError=True,
            )

        fake_session = _FakeClientSession(
            _build_full_upstream_tools(),
            responses={"get_profile": profile_handler},
        )
        client = KiteMCPClient(mcp_client=_FakeMultiServerMCPClient(fake_session))

        async with client:
            # First check at 05:30 IST probes get_profile -> logged in
            t_before = datetime(2026, 11, 26, 5, 30, tzinfo=IST)
            assert await client.is_logged_in(current_dt=t_before) is True
            assert profile_calls == 1

            # Check at 05:59 IST uses cached auth (before 06:00 IST boundary)
            t_still_valid = datetime(2026, 11, 26, 5, 59, tzinfo=IST)
            assert await client.is_logged_in(current_dt=t_still_valid) is True
            assert profile_calls == 1

            # Check at 06:01 IST crosses 06:00 AM IST -> invalidates and re-probes
            t_after = datetime(2026, 11, 26, 6, 1, tzinfo=IST)
            assert await client.is_logged_in(current_dt=t_after) is False
            assert profile_calls == 2
            assert client._logged_in is False

    def test_extract_tool_result_text_variants(self):
        assert extract_tool_result_text(None) == ""
        assert extract_tool_result_text("plain") == "plain"
        assert extract_tool_result_text([{"type": "text", "text": "hello"}]) == "hello"
        res = CallToolResult(content=[TextContent(type="text", text="abc")], isError=False)
        assert extract_tool_result_text(res) == "abc"


class TestSettingsPrecedence:
    """Verify CLI > Env > .env > Defaults hierarchy and safety flags."""

    def test_default_settings(self):
        settings = load_settings(cli_overrides={})
        assert settings.dry_run is True
        assert settings.kite_mcp_url == DEFAULT_KITE_MCP_URL
        assert settings.max_risk_per_trade_pct == 0.01
        assert settings.max_position_size_pct == 0.10
        assert settings.max_sector_size_pct == 0.25

    def test_env_overrides_default(self, monkeypatch):
        monkeypatch.setenv("DRY_RUN", "false")
        monkeypatch.setenv("KITE_MCP_URL", "http://localhost:8000/mcp")
        settings = load_settings()
        assert settings.dry_run is False
        assert settings.kite_mcp_url == "http://localhost:8000/mcp"

    def test_cli_overrides_env(self, monkeypatch):
        monkeypatch.setenv("DRY_RUN", "false")
        monkeypatch.setenv("KITE_MCP_URL", "http://env-url/mcp")
        settings = load_settings(cli_overrides={"dry_run": True, "kite_mcp_url": "http://cli-url/mcp"})
        assert settings.dry_run is True
        assert settings.kite_mcp_url == "http://cli-url/mcp"

    def test_ddpi_warning_emitted_when_false(self):
        settings = Settings(zerodha_ddpi_enabled=False)
        with pytest.warns(UserWarning, match="ZERODHA_DDPI_ENABLED is False"):
            assert settings.check_ddpi_status() is False

    def test_ddpi_no_warning_when_true(self):
        settings = Settings(zerodha_ddpi_enabled=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert settings.check_ddpi_status() is True


class TestConfigPrecedenceAndDotenvIsolation:
    """Verify _CLI_OVERRIDES survive set_provider() and imports never mutate os.environ."""

    def test_cli_overrides_preserved_across_set_provider_and_reloads(self, monkeypatch):
        monkeypatch.setenv("DRY_RUN", "true")
        monkeypatch.setenv("KITE_MCP_URL", "http://env/mcp")

        get_settings(
            force_reload=True,
            dry_run=False,
            kite_mcp_url="http://cli-failover:8080/mcp",
            zerodha_ddpi_enabled=True,
        )
        set_provider("claude", "claude-sonnet-4-20250514")

        reloaded = get_settings(force_reload=True)
        assert reloaded.llm_provider == "claude"
        assert reloaded.claude_model == "claude-sonnet-4-20250514"
        assert reloaded.dry_run is False
        assert reloaded.kite_mcp_url == "http://cli-failover:8080/mcp"
        assert reloaded.zerodha_ddpi_enabled is True
        assert get_config().provider == "claude"

    def test_dotenv_not_mutating_os_environ_and_custom_dotenv_works(self, tmp_path, monkeypatch):
        cwd_env = tmp_path / ".env"
        cwd_env.write_text("ANTHROPIC_API_KEY=from-cwd-dotenv\nKITE_MCP_URL=http://cwd/mcp\n", encoding="utf-8")
        custom_env = tmp_path / "custom.env"
        custom_env.write_text("KITE_MCP_URL=http://custom/mcp\n", encoding="utf-8")

        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("KITE_MCP_URL", raising=False)

        import importlib

        import src.core.config as core_cfg
        import src.llm.claude as claude_mod

        importlib.reload(core_cfg)
        importlib.reload(claude_mod)

        # Importing must NOT inject .env keys into os.environ
        assert "ANTHROPIC_API_KEY" not in os.environ
        assert "KITE_MCP_URL" not in os.environ

        # Custom dotenv_path works cleanly without being shadowed by CWD .env
        loaded = load_settings(dotenv_path=custom_env)
        assert loaded.kite_mcp_url == "http://custom/mcp"

        # _get_anthropic_client reads .env fallback without mutating os.environ
        client = claude_mod._get_anthropic_client()
        assert client.api_key == "from-cwd-dotenv"
        assert "ANTHROPIC_API_KEY" not in os.environ


class TestSQLiteLedger:
    """Verify CRUD and business rules on all SQLite tables."""

    @pytest.fixture
    def ledger(self, tmp_path):
        db_path = tmp_path / "test_copilot.db"
        return SQLiteLedger(db_path=db_path)

    def test_positions_ledger_crud(self, ledger):
        pos_id = ledger.record_position(
            tradingsymbol="INFY",
            entry_price=1500.0,
            quantity=50,
            current_stop_loss=1440.0,
            target_price=1650.0,
            isin="INE009A01021",
            thesis="200-DMA pullback support",
        )
        assert pos_id > 0

        open_positions = ledger.get_open_positions()
        assert len(open_positions) == 1
        assert open_positions[0]["tradingsymbol"] == "INFY"
        assert open_positions[0]["quantity"] == 50
        assert open_positions[0]["current_stop_loss"] == 1440.0

        updated = ledger.update_position_stop(pos_id, 1475.0)
        assert updated is True
        open_positions = ledger.get_open_positions()
        assert open_positions[0]["current_stop_loss"] == 1475.0

        closed = ledger.close_position(pos_id)
        assert closed is True
        assert len(ledger.get_open_positions()) == 0

    def test_gtt_audit_log(self, ledger):
        log_id = ledger.log_gtt_action(
            trigger_id=1234567,
            action="PLACE",
            stage=1,
            tradingsymbol="RELIANCE",
            trigger_price=2450.0,
            limit_price=2462.25,
            quantity=40,
            status="ACTIVE",
            request_payload={"order_type": "LIMIT"},
            response_payload={"trigger_id": 1234567},
        )
        assert log_id > 0

        history = ledger.get_gtt_audit_history("RELIANCE")
        assert len(history) == 1
        assert history[0]["trigger_id"] == 1234567
        assert history[0]["action"] == "PLACE"
        assert isinstance(history[0]["trigger_id"], int)

    def test_pending_buy_cash_reservation(self, ledger):
        assert ledger.get_total_pending_buy_cash() == 0.0

        c1 = ledger.commit_pending_buy_cash("TCS", 75000.0, trigger_id=101)
        ledger.commit_pending_buy_cash("HDFCBANK", 50000.0, trigger_id=102)

        assert ledger.get_total_pending_buy_cash() == 125000.0

        released = ledger.release_pending_buy_cash(commit_id=c1)
        assert released == 1
        assert ledger.get_total_pending_buy_cash() == 50000.0

        released2 = ledger.release_pending_buy_cash(trigger_id=102)
        assert released2 == 1
        assert ledger.get_total_pending_buy_cash() == 0.0

    def test_screener_cache_ttl(self, ledger):
        sample_data = {"pe_ratio": 22.5, "roe": 18.2, "market_cap_cr": 150000}
        ledger.set_screener_cache("TITAN", sample_data, ttl_days=60)

        cached = ledger.get_screener_cache("TITAN")
        assert cached is not None
        assert cached["pe_ratio"] == 22.5

        assert ledger.get_screener_cache("UNKNOWN") is None

    def test_wal_mode_enabled_once_and_memory_db_works(self, ledger, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "test_copilot.db"))
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        conn.close()
        assert mode.lower() == "wal"

        mem_ledger = SQLiteLedger(":memory:")
        mem_ledger.commit_pending_buy_cash("INFY", 10000.0, trigger_id=99)
        assert mem_ledger.get_total_pending_buy_cash() == 10000.0

    def test_pending_buy_commits_expiry_filtering_and_purge(self, ledger):
        now_iso = "2026-11-26T12:00:00+00:00"
        ledger.commit_pending_buy_cash("INFY", 40000.0, trigger_id=1, expires_at="2026-11-26T11:59:59Z")
        ledger.commit_pending_buy_cash("TCS", 50000.0, trigger_id=2, expires_at="2026-11-26T13:00:00")
        ledger.commit_pending_buy_cash("WIPRO", 30000.0, trigger_id=3, expires_at=None)

        assert ledger.get_total_pending_buy_cash(now_iso=now_iso) == 80000.0
        active = ledger.get_pending_buy_commits(active_only=True, now_iso=now_iso)
        assert {c["tradingsymbol"] for c in active} == {"TCS", "WIPRO"}
        all_rows = ledger.get_pending_buy_commits(active_only=False, now_iso=now_iso)
        assert len(all_rows) == 3

        purged = ledger.purge_expired_pending_buy_commits(now_iso=now_iso)
        assert purged == 1
        assert len(ledger.get_pending_buy_commits(active_only=False, now_iso=now_iso)) == 2

    def test_recent_gtt_proposal_dedup_and_idempotency_keys(self, ledger):
        t0 = "2026-11-26T10:00:00+00:00"
        t10 = "2026-11-26T10:00:10+00:00"
        t31 = "2026-11-26T10:00:31+00:00"

        ledger.record_gtt_proposal("INFY", "STAGE_1_BUY_DIP", now_iso=t0)
        assert ledger.has_recent_gtt_proposal("INFY", 1, window_seconds=30, now_iso=t10) is True
        assert ledger.has_recent_gtt_proposal("INFY", 2, window_seconds=30, now_iso=t10) is False
        assert ledger.has_recent_gtt_proposal("INFY", 1, window_seconds=30, now_iso=t31) is False

        # Rejected audit log entry should not block new proposals
        ledger.log_gtt_action(
            trigger_id=0,
            action="REJECT",
            stage=2,
            tradingsymbol="TCS",
            trigger_price=3000.0,
            limit_price=2950.0,
            quantity=10,
            status="REJECTED_BY_USER",
        )
        assert ledger.has_recent_gtt_proposal("TCS", 2, window_seconds=30) is False

        # Idempotency keys
        assert ledger.has_executed_idempotency_key("thread-1:stage1:INFY") is False
        ledger.record_idempotency_key(
            "thread-1:stage1:INFY",
            tradingsymbol="INFY",
            stage=1,
            trigger_id=55555,
            status="SIMULATED",
        )
        assert ledger.has_executed_idempotency_key("thread-1:stage1:INFY") is True
        rec = ledger.get_idempotency_record("thread-1:stage1:INFY")
        assert rec is not None
        assert rec["trigger_id"] == 55555

    def test_screener_cache_naive_timestamp_and_expiry(self, ledger):
        naive_recent = datetime.now(UTC).replace(tzinfo=None).isoformat()
        naive_stale = (datetime.now(UTC) - timedelta(days=90)).replace(tzinfo=None).isoformat()

        with ledger._get_connection() as conn:
            conn.execute(
                "INSERT INTO screener_cache (symbol, data_json, fetched_at, ttl_days) VALUES (?, ?, ?, ?)",
                ("INFY", json.dumps({"roe": 30.0}), naive_recent, 60),
            )
            conn.execute(
                "INSERT INTO screener_cache (symbol, data_json, fetched_at, ttl_days) VALUES (?, ?, ?, ?)",
                ("OLD", json.dumps({"roe": 10.0}), naive_stale, 60),
            )
            conn.execute(
                "INSERT INTO screener_cache (symbol, data_json, fetched_at, ttl_days) VALUES (?, ?, ?, ?)",
                ("BAD", json.dumps({"roe": 10.0}), "not-a-timestamp", 60),
            )

        assert ledger.get_screener_cache("INFY") == {"roe": 30.0}
        assert ledger.get_screener_cache("OLD") is None
        assert ledger.get_screener_cache("BAD") is None

    def test_record_position_defaults_entry_date_to_ist(self, ledger, monkeypatch):
        from src.storage import ledger as ledger_mod

        class _FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                base_utc = datetime(2026, 11, 26, 20, 0, 0, tzinfo=UTC)
                if tz is not None:
                    return base_utc.astimezone(tz)
                return base_utc.replace(tzinfo=None)

        monkeypatch.setattr(ledger_mod, "datetime", _FakeDatetime)
        pos_id = ledger.record_position(
            tradingsymbol="TCS",
            entry_price=3500.0,
            quantity=10,
            current_stop_loss=3350.0,
            target_price=3800.0,
        )
        assert pos_id > 0
        positions = ledger.get_open_positions()
        # 2026-11-26 20:00 UTC == 2026-11-27 01:30 IST
        assert positions[0]["entry_date"] == "2026-11-27"

    def test_log_gtt_action_rejects_bool_trigger_id(self, ledger):
        for bad_id in (True, False):
            with pytest.raises(ValueError, match="not bool"):
                ledger.log_gtt_action(
                    trigger_id=bad_id,  # type: ignore[arg-type]
                    action="PLACE",
                    stage=1,
                    tradingsymbol="INFY",
                    trigger_price=1460.0,
                    limit_price=1467.3,
                    quantity=10,
                    status="DRY_RUN_PLACED",
                )

    def test_pending_buy_commits_sector_migration_and_backward_compat(self, tmp_path):
        db_path = tmp_path / "legacy_commits.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            """
            CREATE TABLE pending_buy_commits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tradingsymbol TEXT NOT NULL,
                allocated_cash REAL NOT NULL,
                trigger_id INTEGER,
                created_at TEXT NOT NULL,
                expires_at TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO pending_buy_commits (tradingsymbol, allocated_cash, trigger_id, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            ("OLDCO", 25000.0, 10, "2026-11-26T10:00:00+00:00", None),
        )
        conn.commit()
        conn.close()

        migrated = SQLiteLedger(db_path=db_path)
        migrated.commit_pending_buy_cash("TCS", 50000.0, trigger_id=11, sector="IT")
        migrated.commit_pending_buy_cash("INFY", 30000.0, trigger_id=12)

        rows = {r["tradingsymbol"]: r for r in migrated.get_pending_buy_commits()}
        assert rows["OLDCO"]["sector"] is None
        assert rows["TCS"]["sector"] == "IT"
        assert rows["INFY"]["sector"] is None


class TestTradeAuditLogger:
    """Verify structured JSONL trade event logging."""

    def test_trade_logger_events_and_zero_limit(self, tmp_path):
        log_file = tmp_path / "test_trade_audit.jsonl"
        audit = TradeAuditLogger(log_path=log_file)

        event1 = audit.log_event(
            event_type="GTT_PROPOSED",
            tradingsymbol="LT",
            action="BUY",
            stage=1,
            dry_run=True,
            details={"trigger_price": 3500.0, "qty": 28},
        )
        assert event1["event_type"] == "GTT_PROPOSED"
        assert event1["dry_run"] is True

        event2 = audit.log_event(
            event_type="GTT_SUBMITTED",
            tradingsymbol="LT",
            action="BUY",
            stage=1,
            dry_run=True,
            trigger_id=987654,
            details={"status": "SIMULATED_SUCCESS"},
        )
        assert event2["trigger_id"] == 987654

        recent = audit.read_recent_events(limit=10)
        assert len(recent) == 2
        assert recent[0]["tradingsymbol"] == "LT"
        assert recent[1]["trigger_id"] == 987654
        assert audit.read_recent_events(limit=0) == []
        assert audit.read_recent_events(limit=-3) == []

    def test_trade_logger_enforces_chmod_600_on_posix(self, tmp_path, monkeypatch):
        log_file = tmp_path / "secure_audit.jsonl"
        monkeypatch.setattr(sys, "platform", "linux")
        chmod_calls: list[tuple[Path, int]] = []

        def fake_chmod(path, mode):
            chmod_calls.append((Path(path), mode))

        monkeypatch.setattr("src.audit.trade_logger.os.chmod", fake_chmod)
        TradeAuditLogger(log_path=log_file)
        assert (log_file, 0o600) in chmod_calls


class TestSessionHealthBadge:
    """Verify IST daily 6:00 AM session expiration calculation."""

    def test_expiry_countdown_returns_valid_time(self):
        hours, minutes, expiring_soon = get_ist_session_expiry_info()
        assert 0 <= hours <= 24
        assert 0 <= minutes < 60
        assert isinstance(expiring_soon, bool)

    def test_expiry_deterministic_boundaries(self):
        # 05:30 IST -> 0h 30m left, expiring_soon=True
        assert get_ist_session_expiry_info(datetime(2026, 11, 26, 5, 30, tzinfo=IST)) == (0, 30, True)
        # 05:00 IST -> 1h 0m left, expiring_soon=False (3600s is not < 3600)
        assert get_ist_session_expiry_info(datetime(2026, 11, 26, 5, 0, tzinfo=IST)) == (1, 0, False)
        # 06:00 IST -> next day 06:00 -> 24h 0m left, expiring_soon=False
        assert get_ist_session_expiry_info(datetime(2026, 11, 26, 6, 0, tzinfo=IST)) == (24, 0, False)
        # UTC midnight == 05:30 IST -> (0, 30, True)
        assert get_ist_session_expiry_info(datetime(2026, 11, 26, 0, 0, tzinfo=UTC)) == (0, 30, True)


class TestClaudeCorporateEventsTool:
    """Verify PortfolioAssistant._execute_tool handles get_corporate_events via BSEEventsAdapter."""

    @pytest.mark.asyncio
    async def test_execute_get_corporate_events(self):
        from src.llm.claude import PortfolioAssistant

        mock_adapter = MagicMock()
        mock_adapter.get_corporate_events = AsyncMock(
            return_value=[
                {"symbol": "INFY", "title": "Board Meeting", "date": "2026-11-30"},
                {"symbol": "INFY", "title": "Interim Dividend", "date": "2026-12-05"},
            ]
        )
        mock_adapter.close = AsyncMock()

        assistant = PortfolioAssistant(kite_client=MagicMock(), provider=MagicMock())
        with patch("src.data.providers.bse_adapter.BSEEventsAdapter", return_value=mock_adapter):
            raw = await assistant._execute_tool("get_corporate_events", {"symbol": "infy", "limit": 1})

        payload = json.loads(raw)
        assert len(payload["data"]) == 1
        assert payload["data"][0]["title"] == "Board Meeting"
        assert "fetched_at" in payload
        mock_adapter.get_corporate_events.assert_awaited_once_with("INFY")
        mock_adapter.close.assert_awaited_once()


class TestSymbolToolsAndHygiene:
    """Verify symbol_tools offline guard and repo cleanup hygiene."""

    def test_extract_symbol_never_fetches_network_under_pytest(self, tmp_path, monkeypatch):
        monkeypatch.setattr(symbol_tools, "_CACHE_DIR", tmp_path / "data")
        monkeypatch.setattr(symbol_tools, "_CACHE_FILE", tmp_path / "data" / "nse_symbols.json")
        monkeypatch.setattr(symbol_tools, "_nse_loaded", False)
        monkeypatch.setattr(symbol_tools, "_nse_name_to_symbol", {})
        monkeypatch.setattr(symbol_tools, "_nse_symbols", set())

        with patch("src.agents.tools.symbol_tools.httpx.Client") as mock_client:
            assert symbol_tools.extract_symbol("Is Reliance a good buy?") == "RELIANCE"
            assert symbol_tools.extract_symbol("Fundamentals of HDFCBANK") == "HDFCBANK"

        mock_client.assert_not_called()
        assert not (tmp_path / "data" / "nse_symbols.json").exists()

    def test_fetch_nse_equity_list_offline_mode_and_force_network(self, monkeypatch):
        monkeypatch.setenv("OFFLINE_MODE", "true")
        with patch("src.agents.tools.symbol_tools.httpx.Client") as mock_client:
            assert symbol_tools._fetch_nse_equity_list(force_network=True) == {}
        mock_client.assert_not_called()

        monkeypatch.delenv("OFFLINE_MODE", raising=False)
        fake_resp = MagicMock()
        fake_resp.text = "SYMBOL,NAME OF COMPANY\nINFY,Infosys Limited\n"
        fake_resp.raise_for_status = MagicMock()
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.get.return_value = fake_resp

        with patch("src.agents.tools.symbol_tools.httpx.Client", return_value=fake_client):
            parsed = symbol_tools._fetch_nse_equity_list(force_network=True)

        assert parsed == {"INFY": "Infosys Limited"}
        fake_client.__exit__.assert_called_once()

    def test_repo_hygiene_lyzr_removed_and_ingestion_uses_structlog(self):
        repo_root = Path(__file__).resolve().parents[1]
        assert not (repo_root / "src" / "lyzr.py").exists()
        ingestion_src = (repo_root / "src" / "data" / "ingestion.py").read_text(encoding="utf-8")
        assert "import structlog" in ingestion_src
        assert "print(" not in ingestion_src
