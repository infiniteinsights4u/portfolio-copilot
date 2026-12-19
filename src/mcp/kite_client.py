"""Backwards compatibility adapter for Kite MCP client.

Re-exports KiteMCPClient from src.broker.kite_mcp_client as KiteClient.
"""

from __future__ import annotations

from src.broker.kite_mcp_client import (
    ALLOWED_TOOLS,
    GTT_WRITE_TOOLS,
    PROHIBITED_TOOLS,
    READ_ONLY_TOOLS,
    AuthenticationError,
    KiteBrokerError,
    KiteMCPClient,
    KiteMCPSessionError,
    LoginResult,
    ProhibitedToolError,
    ToolCallInterceptor,
)
from src.broker.kite_mcp_client import extract_tool_result_text as extract_text
from src.broker.kite_mcp_client import parse_json_result as parse_json_response

# Alias KiteMCPClient as KiteClient for drop-in compatibility
KiteClient = KiteMCPClient

__all__ = [
    "ALLOWED_TOOLS",
    "GTT_WRITE_TOOLS",
    "PROHIBITED_TOOLS",
    "READ_ONLY_TOOLS",
    "AuthenticationError",
    "KiteBrokerError",
    "KiteClient",
    "KiteMCPClient",
    "KiteMCPSessionError",
    "LoginResult",
    "ProhibitedToolError",
    "ToolCallInterceptor",
    "extract_text",
    "parse_json_response",
]
