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

import anyio
import httpcore
import httpx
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
from mcp.shared.exceptions import McpError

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

_TRANSIENT_HTTP_CODES: set[int] = {429, 502, 503, 504, 522}


class ProhibitedToolError(PermissionError):
    """Raised when an attempt is made to call a forbidden order tool."""


class AuthenticationError(Exception):
    """Raised when Kite OAuth session has expired or user is not logged in."""


class KiteBrokerError(Exception):
    """Raised when the Kite MCP server reports a deterministic tool error (isError=True).

    Previously these errors were silently flattened into empty lists/dicts by
    ``parse_json_result`` defaults, making broker downtime indistinguishable
    from an empty portfolio. Callers MUST distinguish this error from an
    empty result: never treat a raised KiteBrokerError as "0 holdings".
    """

    def __init__(self, tool_name: str, message: str) -> None:
        self.tool_name = tool_name
        self.message = message
        super().__init__(f"Kite MCP tool '{tool_name}' returned an error: {message}")


class KiteMCPSessionError(Exception):
    """Raised when the persistent Streamable HTTP session died mid-call.

    The owning client is marked disconnected and the session is torn down; read
    tools are reconnected and replayed once by ``KiteMCPClient.call_tool``, while
    write tools are NEVER replayed (duplicate-GTT risk).
    """


# Regex-based transient detection. Never match bare 3-digit numbers: deterministic
# broker errors carry prices ("522.00", "Rs. 1522.50"), quantities ("42900 lots"),
# and IDs ("Order 42910") that would false-positive and burn the retry budget.
# A status code only counts as transient when an explicit HTTP/status/error/returned
# context word precedes it, and it must not be a prefix of a longer numeric value.
# Human phrases ("rate limit", "cloudflare", "gateway timeout") and exception
# response.status_code are covered separately by _TRANSIENT_ERROR_PHRASES /
# _TRANSIENT_HTTP_CODES in _is_transient_error.
# Trailing "." is allowed ("HTTP 502." at sentence end) but a decimal
# continuation ("522.00") must still be rejected, hence (?!.\d)(?!\d)\b.
_TRANSIENT_CODE_RE = re.compile(
    r"\b(?:http(?:/\d(?:\.\d)?)?|status(?:\s*code)?|error(?:\s*code)?|code|returned)"
    r"\s*[:=]?\s*(?:429|502|503|504|522)(?!\.\d)(?!\d)\b",
    re.IGNORECASE,
)
_TRANSIENT_ERROR_PHRASES: tuple[str, ...] = (
    "rate limit",
    "too many requests",
    "cloudflare",
    "gateway timeout",
)

# Indicators that the persistent Streamable HTTP session died mid-call.
# Scope "session closed/expired" to MCP/transport/HTTP context so broker
# market-session errors (e.g. "Market post-market session closed") surface
# as KiteBrokerError rather than triggering a reconnect.
_SESSION_DEAD_RE = re.compile(
    r"(?:mcp|http|transport|stream|client|server)\s+session\s+(?:expired|closed|not found|terminated)|"
    r"transport (?:error|closed)|"
    r"connection (?:closed|refused|reset)|"
    r"end of stream|closed resource|"
    r"httpx\.|connect(?:ion)?error|all connection attempts failed|"
    r"server disconnected|stream (?:error|disconnected)",
    re.IGNORECASE,
)

# True transport/disconnect exception types that unambiguously indicate the
# persistent Streamable HTTP session died. Matched by class (not by root
# module) so protocol-level mcp.shared.exceptions.McpError (e.g. JSON-RPC
# -32602) and exceptions carrying a response (httpx.HTTPStatusError with
# 429/502/503/504/522) never tear down a healthy session. httpcore
# ReadError/WriteError derive from NetworkError, so the bases suffice; this
# httpcore version exposes ReadTimeout/WriteTimeout (no ReadTimeoutError).
_SESSION_DEAD_EXCEPTION_TYPES: tuple[type[BaseException], ...] = (
    httpx.TransportError,
    httpcore.NetworkError,
    httpcore.RemoteProtocolError,
    httpcore.ReadTimeout,
    httpcore.WriteTimeout,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
)

# Narrow explicit phrases that treat a *successful* (isError=False) result as
# a dead session. Deliberately stricter than _SESSION_DEAD_RE: successful
# responses legitimately quote transport words (e.g. an order status_message
# containing "connection reset") and must not kill a healthy session.
_SESSION_DEAD_OK_RESULT_RE = re.compile(
    r"mcp\s+session\s+(?:expired|closed|terminated|not found)",
    re.IGNORECASE,
)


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
        on_session_dead: Callable[[str], None] | None = None,
    ) -> None:
        self.max_retries = max(1, int(max_retries))
        self.initial_backoff_sec = initial_backoff_sec
        self.backoff_multiplier = backoff_multiplier
        self.on_auth_error = on_auth_error
        # Called with the tool name when a persistent-session death is detected,
        # so the owning client can mark itself disconnected for safe reconnect.
        self.on_session_dead = on_session_dead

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
        if any(phrase in lower for phrase in _TRANSIENT_ERROR_PHRASES):
            return True
        return _TRANSIENT_CODE_RE.search(text) is not None

    @staticmethod
    def _is_session_dead_error(text: str, exc: BaseException | None = None) -> bool:
        """Classify whether ``exc``/``text`` indicates a dead persistent session.

        Only true transport/disconnect exception types (_SESSION_DEAD_EXCEPTION_TYPES)
        classify as session-dead by type. Exceptions carrying a response
        (e.g. httpx.HTTPStatusError with 429/502/503/504/522) and protocol-level
        mcp.shared.exceptions.McpError (e.g. JSON-RPC -32602 invalid params)
        are explicitly excluded — they belong to the retry/deterministic-error
        paths and must not tear down a healthy session. The string pattern is
        kept only as a fallback for wrapped connection errors.
        """
        if exc is not None and not isinstance(exc, (ProhibitedToolError, AuthenticationError)):
            if isinstance(exc, McpError) or hasattr(exc, "response"):
                return False
            if isinstance(exc, _SESSION_DEAD_EXCEPTION_TYPES):
                return True
        return _SESSION_DEAD_RE.search(text) is not None

    def _notify_auth_error(self) -> None:
        if self.on_auth_error is not None:
            try:
                self.on_auth_error()
            except Exception:
                pass

    def _notify_session_dead(self, tool_name: str) -> None:
        if self.on_session_dead is not None:
            try:
                self.on_session_dead(tool_name)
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

    def _raise_for_session_dead(self, tool_name: str, exc: BaseException) -> None:
        """Signal persistent-session death to the owning client and raise a clean error.

        Write tools must NEVER be replayed after a possible transport failure (the
        broker may have accepted the request before the session dropped, and a
        replay would create a duplicate GTT). The owning client is notified so it
        can mark itself disconnected; the next call reconnects fresh.
        """
        self._notify_session_dead(tool_name)
        raise KiteMCPSessionError(f"MCP session appears dead while calling '{tool_name}': {exc}") from exc

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        """Intercept LangChain MCP tool execution with allowlist, retry, and auth checks."""
        self._validate_tool_name(request.name)
        is_write = request.name in GTT_WRITE_TOOLS
        backoff = self.initial_backoff_sec

        for attempt in range(1, self.max_retries + 1):
            try:
                result = await handler(request)
            except ProhibitedToolError:
                raise
            except AuthenticationError:
                self._notify_auth_error()
                raise
            except KiteMCPSessionError:
                raise
            except Exception as e:
                err_text = str(e)

                # Evaluate the retryable path BEFORE session-dead detection:
                # transient HTTP statuses (429/502/503/504/522) carried on a
                # response must retry with exponential backoff instead of
                # triggering _raise_for_session_dead on a healthy session.
                if attempt < self.max_retries and self._retryable_exception(
                    err_text, e, is_write=is_write
                ):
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

                if _SESSION_DEAD_RE.search(err_text) is not None:
                    self._raise_for_session_dead(request.name, e)

                if self._is_auth_error(err_text):
                    self._notify_auth_error()
                    raise AuthenticationError(
                        f"Kite session expired or not authenticated: {e}"
                    ) from e

                if self._is_session_dead_error(err_text, e):
                    self._raise_for_session_dead(request.name, e)

                raise

            should_retry = self._process_result(
                request.name, result, attempt, backoff, is_write=is_write
            )
            if not should_retry:
                return result
            await asyncio.sleep(backoff)
            backoff *= self.backoff_multiplier

        raise RuntimeError(f"MCP tool '{request.name}' failed after {self.max_retries} attempts")

    def _retryable_exception(
        self, err_text: str, exc: BaseException, is_write: bool = False
    ) -> bool:
        """Decide whether an exception path may be retried at all.

        GTT write tools are never retried on ambiguous transport failures: if the
        session died after Zerodha accepted the mutation, a replay would create a
        duplicate GTT. Only an explicit HTTP 4xx/5xx status (request definitely
        rejected) may be retried, for either tool class.
        """
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code is not None:
            return self._is_transient_error(err_text, exc)
        if is_write:
            return False
        return self._is_transient_error(err_text, exc)

    def _process_result(
        self,
        tool_name: str,
        result: MCPToolCallResult,
        attempt: int,
        backoff: float,
        is_write: bool = False,
    ) -> bool:
        """Inspect a tool result for auth/transient/deterministic errors.

        Returns True iff the result is a retryable transient ``isError`` on a
        read-only tool with remaining attempts (caller must sleep ``backoff``
        and retry). Returns False when the result is acceptable. Raises
        ``AuthenticationError``, ``KiteMCPSessionError``, ``RuntimeError``
        (transient exhausted or write tool), or ``KiteBrokerError``.
        """
        text = extract_tool_result_text(result)
        is_err = bool(getattr(result, "isError", False))

        if is_err:
            if self._is_session_dead_error(text):
                self._raise_for_session_dead(tool_name, RuntimeError(text))
        elif _SESSION_DEAD_OK_RESULT_RE.search(text) is not None:
            # Success path: only the narrow explicit "mcp session ..." phrases
            # count as session death. Generic transport patterns in an
            # otherwise-successful payload (e.g. a status_message quoting
            # "connection reset") must not tear down a healthy session.
            self._raise_for_session_dead(tool_name, RuntimeError(text))

        if self._is_auth_error(text) and (
            is_err or "please log in first" in text.lower() or "not logged in" in text.lower()
        ):
            self._notify_auth_error()
            raise AuthenticationError(
                f"Kite session expired or not authenticated: {text}"
            )

        if is_err and self._is_transient_error(text):
            # Read tools: retry transient results. Write tools: never replay an
            # isError result — even though isError implies rejection, keeping the
            # rule uniform avoids any duplicate-GTT edge case on ambiguous retries.
            can_retry = attempt < self.max_retries and not is_write
            if can_retry:
                logger.warning(
                    "mcp_transient_is_error_retry",
                    tool=tool_name,
                    attempt=attempt,
                    backoff=backoff,
                    error=text,
                )
                return True
            raise RuntimeError(
                f"MCP transient error on '{tool_name}' after {self.max_retries} attempts: {text}"
            )

        if is_err:
            # Deterministic broker error (InputException, HTTP 500, upstream Kite
            # failure). Raise instead of silently collapsing to [] / {}.
            logger.error("mcp_tool_error_result", tool=tool_name, error=text)
            raise KiteBrokerError(tool_name, text)

        return False

    async def execute_with_retry(
        self,
        call_fn: Callable[..., Any],
        tool_name: str,
        args: dict[str, Any],
    ) -> Any:
        """Backward-compatible helper executing a callable with retry and auth detection."""
        self._validate_tool_name(tool_name)
        is_write = tool_name in GTT_WRITE_TOOLS
        backoff = self.initial_backoff_sec

        for attempt in range(1, self.max_retries + 1):
            try:
                result = await call_fn(tool_name, args)
            except ProhibitedToolError:
                raise
            except AuthenticationError:
                self._notify_auth_error()
                raise
            except KiteMCPSessionError:
                raise
            except Exception as e:
                err_text = str(e)

                # Evaluate the retryable path BEFORE session-dead detection:
                # transient HTTP statuses (429/502/503/504/522) carried on a
                # response must retry with exponential backoff instead of
                # triggering _raise_for_session_dead on a healthy session.
                if attempt < self.max_retries and self._retryable_exception(
                    err_text, e, is_write=is_write
                ):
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

                if _SESSION_DEAD_RE.search(err_text) is not None:
                    self._raise_for_session_dead(tool_name, e)

                if self._is_auth_error(err_text):
                    self._notify_auth_error()
                    raise AuthenticationError(
                        f"Kite session expired or not authenticated: {e}"
                    ) from e

                if self._is_session_dead_error(err_text, e):
                    self._raise_for_session_dead(tool_name, e)

                raise

            should_retry = self._process_result(
                tool_name, result, attempt, backoff, is_write=is_write
            )
            if not should_retry:
                return result
            await asyncio.sleep(backoff)
            backoff *= self.backoff_multiplier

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
            if getattr(self.interceptor, "on_session_dead", None) is None:
                self.interceptor.on_session_dead = self._handle_session_dead
        else:
            self.interceptor = ToolCallInterceptor(
                on_auth_error=self._reset_login_state,
                on_session_dead=self._handle_session_dead,
            )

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

    def _handle_session_dead(self, tool_name: str) -> None:
        """Mark the persistent session dead so the next connect() rebuilds it.

        Synchronous by design (invoked from the interceptor). Full teardown of
        the stale session context happens in call_tool/disconnect; here we only
        flip the connected flag and let reconnect logic take over. GTT write
        calls are never replayed after this fires — duplicate-GTT safety.
        """
        logger.warning("kite_mcp_session_dead", tool=tool_name)
        self._connected = False
        self._tools_by_name = {}

    async def _invoke_tool_once(self, tool_name: str, args: dict[str, Any]) -> str:
        """Invoke the currently registered tool once and normalize the result text.

        Raises:
            KiteMCPSessionError: if the session died mid-call (embedded in an
                isError result that slipped past the interceptor).
        """
        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            raise RuntimeError(
                f"Authorized tool '{tool_name}' is not available on connected MCP server."
            )
        raw_result = await tool.ainvoke(args)
        if getattr(raw_result, "isError", False) and ToolCallInterceptor._is_session_dead_error(
            extract_tool_result_text(raw_result)
        ):
            raise KiteMCPSessionError(
                f"MCP session appears dead during '{tool_name}': "
                f"{extract_tool_result_text(raw_result)}"
            )
        return extract_tool_result_text(raw_result)

    async def call_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> str:
        """Enforce allowlist and execute tool call through the persistent MCP session."""
        self.validate_tool_allowed(tool_name)
        await self.connect()
        call_args = args or {}

        try:
            return await self._invoke_tool_once(tool_name, call_args)
        except AuthenticationError:
            self._reset_login_state()
            raise
        except KiteMCPSessionError:
            if tool_name in GTT_WRITE_TOOLS:
                # Write tool: NEVER replay — the broker may have accepted the
                # mutation before the session dropped. Surface the error so the
                # caller verifies state (get_gtts) before any retry decision.
                await self._teardown_session()
                raise
            # Read-only tool: tear down the stale session, reconnect once, replay.
            await self._teardown_session()
            await self.connect()
            try:
                return await self._invoke_tool_once(tool_name, call_args)
            except KiteMCPSessionError as e:
                raise RuntimeError(
                    f"MCP session failed again while reading '{tool_name}' after reconnect."
                ) from e
            except AuthenticationError:
                self._reset_login_state()
                raise

    async def _teardown_session(self) -> None:
        """Best-effort close of the current session; safe to call when not connected."""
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
            # A torn-down session cannot be considered logged in; clear the
            # cached auth state so is_logged_in() never returns a stale True.
            self._reset_login_state()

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
