"""Hardened Zerodha Kite MCP client using Streamable HTTP with persistent sessions.

Enforces:
1. GTT-Only Brokerage Scope: Strictly allows GTT mutations (place_gtt_order,
   modify_gtt_order, delete_gtt_order) while prohibiting regular order tools
   (place_order, modify_order, cancel_order) for SEBI compliance exemption.
2. Persistent Session: Holds a long-lived Streamable HTTP session via
   langchain-mcp-adapters MultiServerMCPClient.session("kite") + load_mcp_tools.
3. ToolCallInterceptor: Enforces allowlist, overrides blanket upstream
   "destructiveHint" tags, retries transient HTTP 429/522 errors with
   exponential backoff, and resets auth state on session expiration.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import (
    MCPToolCallRequest,
    MCPToolCallResult,
)
from langchain_mcp_adapters.interceptors import (
    ToolCallInterceptor as BaseToolCallInterceptor,
)
from langchain_mcp_adapters.tools import load_mcp_tools

from src.config.settings import get_settings

logger = structlog.get_logger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))

# Strict Tool Allowlist for Zerodha Kite MCP
ALLOWED_TOOLS: set[str] = {
    # Authentication & Profile
    "login",
    "get_profile",
    # Account & Portfolio Reads
    "get_margins",
    "get_holdings",
    "get_positions",
    "get_orders",
    # Ephemeral Market Data Reads
    "get_quotes",
    "get_ltp",
    "get_ohlc",
    "get_historical_data",
    "search_instruments",
    # GTT Order Lifecycle (Exempt from SEBI Static IP & Algo ID rules)
    "get_gtts",
    "place_gtt_order",
    "modify_gtt_order",
    "delete_gtt_order",
}

# Explicitly Prohibited Tools (Hard Safety Boundary)
PROHIBITED_TOOLS: set[str] = {
    "place_order",
    "modify_order",
    "cancel_order",
}

# GTT Write Tools (require HITL interrupt gate)
GTT_WRITE_TOOLS: set[str] = {
    "place_gtt_order",
    "modify_gtt_order",
    "delete_gtt_order",
}

# Read-Only Tools (must not carry upstream destructiveHint=True)
READ_ONLY_TOOLS: set[str] = ALLOWED_TOOLS - GTT_WRITE_TOOLS

_AUTH_ERROR_PHRASES: tuple[str, ...] = (
    "please log in first",
    "log in first",
    "not logged in",
    "unauthenticated",
    "unauthorized",
    "invalid token",
    "token is invalid",
    "token expired",
    "session expired",
    "invalid session",
    "authentication failed",
)

_TRANSIENT_ERROR_PHRASES: tuple[str, ...] = (
    "429",
    "rate limit",
    "too many requests",
    "522",
    "cloudflare",
    "gateway timeout",
)

_TRANSIENT_HTTP_CODES: set[int] = {429, 502, 503, 504, 522}


class ProhibitedToolError(PermissionError):
    """Raised when an attempt is made to call a forbidden order tool."""


class AuthenticationError(Exception):
    """Raised when Kite OAuth session has expired or user is not logged in."""


@dataclass
class LoginResult:
    """Result from Kite login tool."""

    url: str
    message: str


def extract_tool_result_text(result: Any) -> str:
    """Extract plain text string from MCP CallToolResult or LangChain content blocks."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, (list, tuple)):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            elif isinstance(item, (list, tuple)):
                nested = extract_tool_result_text(item)
                if nested:
                    parts.append(nested)
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    if hasattr(result, "content"):
        content = result.content
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, (list, tuple)):
            return extract_tool_result_text(content)
        return str(content)
    return str(result)


def parse_json_result(text: str, default: Any = None) -> Any:
    """Safely parse JSON from tool output text."""
    if not text:
        return default
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def _unwrap_list_payload(data: Any, *keys: str) -> list[dict[str, Any]]:
    """Normalize either a raw list or a wrapped dict payload (e.g. {'data': [...]}) to a list."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in (*keys, "data", "items"):
            val = data.get(key)
            if isinstance(val, list):
                return val
    return []


class ToolCallInterceptor(BaseToolCallInterceptor):
    """LangChain MCP interceptor enforcing allowlist, auth detection, and 429/522 retry."""

    def __init__(
        self,
        max_retries: int = 3,
        initial_backoff_sec: float = 0.5,
        backoff_multiplier: float = 2.0,
        on_auth_error: Callable[[], None] | None = None,
    ) -> None:
        self.max_retries = max(1, int(max_retries))
        self.initial_backoff_sec = float(initial_backoff_sec)
        self.backoff_multiplier = float(backoff_multiplier)
        self.on_auth_error = on_auth_error

    @staticmethod
    def _is_auth_error(text: str) -> bool:
        lower = text.lower()
        return any(phrase in lower for phrase in _AUTH_ERROR_PHRASES)

    @staticmethod
    def _is_transient_error(text: str, exc: BaseException | None = None) -> bool:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in _TRANSIENT_HTTP_CODES:
            return True
        lower = text.lower()
        return any(phrase in lower for phrase in _TRANSIENT_ERROR_PHRASES)

    def _notify_auth_error(self) -> None:
        if self.on_auth_error is not None:
            try:
                self.on_auth_error()
            except Exception:
                pass

    @staticmethod
    def _validate_tool_name(tool_name: str) -> None:
        if tool_name in PROHIBITED_TOOLS:
            msg = (
                f"FATAL: Tool '{tool_name}' is strictly prohibited! "
                "SEBI exemption mandates GTT-only orders; regular order execution is disabled."
            )
            logger.critical("prohibited_tool_blocked", tool=tool_name)
            raise ProhibitedToolError(msg)
        if tool_name not in ALLOWED_TOOLS:
            msg = f"Tool '{tool_name}' is not in the authorized Zerodha Kite MCP allowlist."
            logger.error("unauthorized_tool_blocked", tool=tool_name)
            raise ProhibitedToolError(msg)

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        """Intercept LangChain MCP tool execution with allowlist, retry, and auth checks."""
        self._validate_tool_name(request.name)
        backoff = self.initial_backoff_sec

        for attempt in range(1, self.max_retries + 1):
            try:
                result = await handler(request)
            except ProhibitedToolError:
                raise
            except AuthenticationError:
                self._notify_auth_error()
                raise
            except Exception as e:
                err_text = str(e)
                if self._is_auth_error(err_text):
                    self._notify_auth_error()
                    raise AuthenticationError(
                        f"Kite session expired or not authenticated: {e}"
                    ) from e

                if self._is_transient_error(err_text, e) and attempt < self.max_retries:
                    logger.warning(
                        "mcp_transient_error_retry",
                        tool=request.name,
                        attempt=attempt,
                        backoff=backoff,
                        error=err_text,
                    )
                    await asyncio.sleep(backoff)
                    backoff *= self.backoff_multiplier
                    continue
                raise

            text = extract_tool_result_text(result)
            is_err = bool(getattr(result, "isError", False))

            if self._is_auth_error(text) and (
                is_err or "please log in first" in text.lower() or "not logged in" in text.lower()
            ):
                self._notify_auth_error()
                raise AuthenticationError(
                    f"Kite session expired or not authenticated: {text}"
                )

            if is_err and self._is_transient_error(text):
                if attempt < self.max_retries:
                    logger.warning(
                        "mcp_transient_is_error_retry",
                        tool=request.name,
                        attempt=attempt,
                        backoff=backoff,
                        error=text,
                    )
                    await asyncio.sleep(backoff)
                    backoff *= self.backoff_multiplier
                    continue
                raise RuntimeError(
                    f"MCP transient error on '{request.name}' after {self.max_retries} attempts: {text}"
                )

            return result

        raise RuntimeError(f"MCP tool '{request.name}' failed after {self.max_retries} attempts")

    async def execute_with_retry(
        self,
        call_fn: Callable[..., Any],
        tool_name: str,
        args: dict[str, Any],
    ) -> Any:
        """Backward-compatible helper executing a callable with retry and auth detection."""
        backoff = self.initial_backoff_sec

        for attempt in range(1, self.max_retries + 1):
            try:
                result = await call_fn(tool_name, args)
            except ProhibitedToolError:
                raise
            except AuthenticationError:
                self._notify_auth_error()
                raise
            except Exception as e:
                err_text = str(e)
                if self._is_auth_error(err_text):
                    self._notify_auth_error()
                    raise AuthenticationError(
                        f"Kite session expired or not authenticated: {e}"
                    ) from e

                if self._is_transient_error(err_text, e) and attempt < self.max_retries:
                    logger.warning(
                        "mcp_transient_error_retry",
                        tool=tool_name,
                        attempt=attempt,
                        backoff=backoff,
                        error=err_text,
                    )
                    await asyncio.sleep(backoff)
                    backoff *= self.backoff_multiplier
                    continue
                raise

            text = extract_tool_result_text(result)
            is_err = bool(getattr(result, "isError", False))
            if self._is_auth_error(text) and (
                is_err or "please log in first" in text.lower() or "not logged in" in text.lower()
            ):
                self._notify_auth_error()
                raise AuthenticationError(
                    f"Kite session expired or not authenticated: {text}"
                )

            if is_err and self._is_transient_error(text):
                if attempt < self.max_retries:
                    logger.warning(
                        "mcp_transient_is_error_retry",
                        tool=tool_name,
                        attempt=attempt,
                        backoff=backoff,
                        error=text,
                    )
                    await asyncio.sleep(backoff)
                    backoff *= self.backoff_multiplier
                    continue
                raise RuntimeError(
                    f"MCP transient error on '{tool_name}' after {self.max_retries} attempts: {text}"
                )

            return result

        raise RuntimeError(f"MCP tool '{tool_name}' failed after {self.max_retries} attempts")


class KiteMCPClient:
    """Hardened Kite MCP client with allowlist enforcement and persistent Streamable HTTP session."""

    def __init__(
        self,
        server_url: str | None = None,
        interceptor: ToolCallInterceptor | None = None,
        mcp_client: Any | None = None,
    ) -> None:
        self.server_url = server_url or get_settings().kite_mcp_url
        if interceptor is not None:
            self.interceptor = interceptor
            if getattr(self.interceptor, "on_auth_error", None) is None:
                self.interceptor.on_auth_error = self._reset_login_state
        else:
            self.interceptor = ToolCallInterceptor(on_auth_error=self._reset_login_state)

        self._injected_mcp_client = mcp_client
        self._mcp_client: Any = None
        self._session_cm: Any = None
        self._session: Any = None
        self._tools_by_name: dict[str, BaseTool] = {}
        self._connected: bool = False
        self._logged_in: bool = False
        self._last_auth_ist: datetime | None = None
        self._lock = asyncio.Lock()

    def _reset_login_state(self) -> None:
        self._logged_in = False
        self._last_auth_ist = None

    @staticmethod
    def _now_ist() -> datetime:
        return datetime.now(IST)

    @staticmethod
    def _latest_6am_ist(now_ist: datetime) -> datetime:
        today_6am = now_ist.replace(hour=6, minute=0, second=0, microsecond=0)
        if now_ist >= today_6am:
            return today_6am
        return today_6am - timedelta(days=1)

    def validate_tool_allowed(self, tool_name: str) -> None:
        """Validate tool name against strict allowlist.

        Raises:
            ProhibitedToolError: If tool is in PROHIBITED_TOOLS or not in ALLOWED_TOOLS.
        """
        if tool_name in PROHIBITED_TOOLS:
            msg = (
                f"FATAL: Tool '{tool_name}' is strictly prohibited! "
                "SEBI exemption mandates GTT-only orders; regular order execution is disabled."
            )
            logger.critical("prohibited_tool_blocked", tool=tool_name)
            raise ProhibitedToolError(msg)

        if tool_name not in ALLOWED_TOOLS:
            msg = f"Tool '{tool_name}' is not in the authorized Zerodha Kite MCP allowlist."
            logger.error("unauthorized_tool_blocked", tool=tool_name)
            raise ProhibitedToolError(msg)

    async def connect(self) -> None:
        """Establish or ensure persistent Streamable HTTP session to Kite MCP server."""
        async with self._lock:
            if self._connected:
                return
            try:
                self._mcp_client = self._injected_mcp_client or MultiServerMCPClient(
                    {"kite": {"transport": "http", "url": self.server_url}},
                    tool_interceptors=[self.interceptor],
                    handle_tool_errors=True,
                )
                self._session_cm = self._mcp_client.session("kite")
                self._session = await self._session_cm.__aenter__()

                try:
                    raw_tools = await load_mcp_tools(
                        self._session,
                        tool_interceptors=[self.interceptor],
                        server_name="kite",
                        handle_tool_errors=True,
                    )
                except Exception:
                    try:
                        await self._session_cm.__aexit__(None, None, None)
                    except Exception:
                        pass
                    self._session_cm = None
                    self._session = None
                    self._mcp_client = None
                    raise

                filtered: dict[str, BaseTool] = {}
                for tool in raw_tools:
                    if tool.name in PROHIBITED_TOOLS or tool.name not in ALLOWED_TOOLS:
                        continue
                    meta = dict(getattr(tool, "metadata", None) or {})
                    if tool.name in GTT_WRITE_TOOLS:
                        meta.update(
                            {
                                "readOnlyHint": False,
                                "destructiveHint": True,
                                "hitl_required": True,
                            }
                        )
                    else:
                        meta.update(
                            {
                                "readOnlyHint": True,
                                "destructiveHint": False,
                                "hitl_required": False,
                            }
                        )
                    tool.metadata = meta
                    filtered[tool.name] = tool

                self._tools_by_name = filtered
                self._connected = True
                logger.info(
                    "kite_mcp_connected",
                    server_url=self.server_url,
                    tool_count=len(self._tools_by_name),
                )
            except Exception as e:
                logger.error("kite_mcp_connect_failed", server_url=self.server_url, error=str(e))
                raise

    async def disconnect(self) -> None:
        """Cleanly close persistent MCP session."""
        async with self._lock:
            if self._session_cm is not None:
                try:
                    await self._session_cm.__aexit__(None, None, None)
                except Exception:
                    pass
            self._session_cm = None
            self._session = None
            self._mcp_client = None
            self._tools_by_name = {}
            self._connected = False
            self._reset_login_state()
            logger.info("kite_mcp_disconnected")

    async def __aenter__(self) -> KiteMCPClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.disconnect()

    async def list_tools(self) -> list[str]:
        """Return sorted list of authorized tool names exposed by the connected server."""
        await self.connect()
        return sorted(name for name in self._tools_by_name if name in ALLOWED_TOOLS)

    def get_langchain_tools(self) -> list[BaseTool]:
        """Return filtered LangChain StructuredTools with normalized metadata."""
        return [self._tools_by_name[name] for name in sorted(self._tools_by_name)]

    async def call_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> str:
        """Enforce allowlist and execute tool call through the persistent MCP session."""
        self.validate_tool_allowed(tool_name)
        await self.connect()

        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            raise RuntimeError(
                f"Authorized tool '{tool_name}' is not available on connected MCP server."
            )

        try:
            raw_result = await tool.ainvoke(args or {})
        except AuthenticationError:
            self._reset_login_state()
            raise

        return extract_tool_result_text(raw_result)

    # --- High-level typed helper methods ---

    async def login(self) -> LoginResult:
        """Request OAuth login URL."""
        text = await self.call_tool("login")
        url_match = re.search(r"https://kite\.zerodha\.com/connect/login[^\s\)]+", text)
        url = url_match.group(0) if url_match else ""
        return LoginResult(url=url, message=text)

    async def is_logged_in(
        self,
        force_probe: bool = False,
        current_dt: datetime | None = None,
    ) -> bool:
        """Verify if current session is active, respecting the daily 6:00 AM IST reset."""
        if current_dt is None:
            now_ist = self._now_ist()
        elif current_dt.tzinfo is None:
            now_ist = current_dt.replace(tzinfo=IST)
        else:
            now_ist = current_dt.astimezone(IST)

        latest_6am = self._latest_6am_ist(now_ist)
        if (
            self._logged_in
            and not force_probe
            and self._last_auth_ist is not None
            and self._last_auth_ist >= latest_6am
        ):
            return True

        self._reset_login_state()
        try:
            profile = await self.get_profile()
            if profile and profile.get("user_id"):
                self.mark_logged_in(auth_dt=now_ist)
                return True
        except (AuthenticationError, Exception):
            pass
        self._reset_login_state()
        return False

    def mark_logged_in(self, auth_dt: datetime | None = None) -> None:
        """Record local logged-in status and IST authentication timestamp."""
        if auth_dt is None:
            now_ist = self._now_ist()
        elif auth_dt.tzinfo is None:
            now_ist = auth_dt.replace(tzinfo=IST)
        else:
            now_ist = auth_dt.astimezone(IST)
        self._logged_in = True
        self._last_auth_ist = now_ist

    async def get_profile(self) -> dict[str, Any]:
        """Fetch user profile."""
        text = await self.call_tool("get_profile")
        data = parse_json_result(text, {})
        return data if isinstance(data, dict) else {}

    async def get_holdings(self) -> list[dict[str, Any]]:
        """Fetch long-term portfolio holdings."""
        text = await self.call_tool("get_holdings")
        data = parse_json_result(text, [])
        return _unwrap_list_payload(data, "holdings")

    async def get_positions(self) -> dict[str, Any]:
        """Fetch net and day trading positions."""
        text = await self.call_tool("get_positions")
        data = parse_json_result(text, {"net": [], "day": []})
        return data if isinstance(data, dict) else {"net": [], "day": []}

    async def get_orders(self) -> list[dict[str, Any]]:
        """Fetch today's orders."""
        text = await self.call_tool("get_orders")
        data = parse_json_result(text, [])
        return _unwrap_list_payload(data, "orders")

    async def get_margins(self, segment: str | None = None) -> dict[str, Any]:
        """Fetch cash and buying power margins."""
        args = {"segment": segment} if segment else {}
        text = await self.call_tool("get_margins", args)
        data = parse_json_result(text, {})
        return data if isinstance(data, dict) else {}

    async def get_quotes(self, instruments: list[str]) -> dict[str, Any]:
        """Fetch real-time quotes."""
        text = await self.call_tool("get_quotes", {"instruments": instruments})
        data = parse_json_result(text, {})
        return data if isinstance(data, dict) else {}

    async def get_ltp(self, instruments: list[str]) -> dict[str, Any]:
        """Fetch last traded price."""
        text = await self.call_tool("get_ltp", {"instruments": instruments})
        data = parse_json_result(text, {})
        return data if isinstance(data, dict) else {}

    async def get_ohlc(self, instruments: list[str]) -> dict[str, Any]:
        """Fetch OHLC snapshot quotes for instruments."""
        text = await self.call_tool("get_ohlc", {"instruments": instruments})
        data = parse_json_result(text, {})
        return data if isinstance(data, dict) else {}

    async def get_historical_data(
        self,
        instrument_token: int | str,
        from_date: str,
        to_date: str,
        interval: str = "day",
        continuous: bool = False,
        oi: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch historical OHLCV candles from Kite MCP."""
        args: dict[str, Any] = {
            "instrument_token": instrument_token,
            "from_date": from_date,
            "to_date": to_date,
            "interval": interval,
            "continuous": bool(continuous),
            "oi": bool(oi),
        }
        text = await self.call_tool("get_historical_data", args)
        data = parse_json_result(text, [])
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            if isinstance(data.get("candles"), list):
                return data["candles"]
            inner = data.get("data")
            if isinstance(inner, list):
                return inner
            if isinstance(inner, dict) and isinstance(inner.get("candles"), list):
                return inner["candles"]
        return []

    async def search_instruments(self, query: str) -> list[dict[str, Any]]:
        """Search instruments."""
        text = await self.call_tool("search_instruments", {"search_q": query})
        data = parse_json_result(text, [])
        return _unwrap_list_payload(data, "instruments")

    # --- GTT Methods ---

    async def get_gtts(self) -> list[dict[str, Any]]:
        """Fetch active Good Till Triggered orders (normalizes list and dict payloads)."""
        text = await self.call_tool("get_gtts")
        data = parse_json_result(text, [])
        return _unwrap_list_payload(data, "gtts")

    async def place_gtt_order(
        self,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        trigger_type: str,
        trigger_values: list[float],
        limit_prices: list[float],
        quantities: list[int],
        product: str = "CNC",
    ) -> dict[str, Any]:
        """Place a GTT order (Stage 1 Single-Leg Buy or Stage 2 Two-Leg Sell OCO)."""
        args = {
            "tradingsymbol": tradingsymbol.upper(),
            "exchange": exchange.upper(),
            "transaction_type": transaction_type.upper(),
            "trigger_type": trigger_type.lower(),
            "trigger_values": [float(v) for v in trigger_values],
            "limit_prices": [float(p) for p in limit_prices],
            "quantities": [int(q) for q in quantities],
            "product": product.upper(),
        }
        text = await self.call_tool("place_gtt_order", args)
        data = parse_json_result(text, {"raw": text})
        return data if isinstance(data, dict) else {"raw": text}

    async def modify_gtt_order(
        self,
        trigger_id: int,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        trigger_type: str,
        trigger_values: list[float],
        limit_prices: list[float],
        quantities: list[int],
        product: str = "CNC",
    ) -> dict[str, Any]:
        """Modify an active GTT order."""
        if not isinstance(trigger_id, int):
            trigger_id = int(trigger_id)

        args = {
            "trigger_id": trigger_id,
            "tradingsymbol": tradingsymbol.upper(),
            "exchange": exchange.upper(),
            "transaction_type": transaction_type.upper(),
            "trigger_type": trigger_type.lower(),
            "trigger_values": [float(v) for v in trigger_values],
            "limit_prices": [float(p) for p in limit_prices],
            "quantities": [int(q) for q in quantities],
            "product": product.upper(),
        }
        text = await self.call_tool("modify_gtt_order", args)
        data = parse_json_result(text, {"raw": text})
        return data if isinstance(data, dict) else {"raw": text}

    async def delete_gtt_order(self, trigger_id: int) -> dict[str, Any]:
        """Delete an active GTT order ensuring trigger_id is an integer."""
        if not isinstance(trigger_id, int):
            trigger_id = int(trigger_id)

        args = {"trigger_id": trigger_id}
        text = await self.call_tool("delete_gtt_order", args)
        data = parse_json_result(text, {"raw": text})
        return data if isinstance(data, dict) else {"raw": text}
