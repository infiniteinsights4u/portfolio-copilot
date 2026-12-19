"""Claude client with streaming and tool support."""

import json
import os
import re
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import structlog
from anthropic import AsyncAnthropic
from dotenv import dotenv_values, find_dotenv

from src.core.config import get_config
from src.core.observability import trace_llm_call, trace_tool_execution

log = structlog.get_logger()
from src.llm.base import CompletionResponse, StreamEvent, ToolCall
from src.llm.tools import get_all_tools
from src.mcp.kite_client import KiteClient

MAX_TOKENS = 4096
MAX_TOOL_ROUNDS = 10

ALLOWED_TOOLS = {
    "get_holdings", "get_positions", "get_margins",
    "get_quotes", "get_ltp", "search_instruments",
    "search_news", "ingest_stock_news", "get_corporate_events",
}

_SENSITIVE_PATTERNS = [
    (re.compile(r'sk-ant-[A-Za-z0-9_-]+'), '[REDACTED_API_KEY]'),
    (re.compile(r'Bearer\s+[A-Za-z0-9_.-]+'), 'Bearer [REDACTED]'),
    (re.compile(r'"(access_token|request_token|enctoken)"\s*:\s*"[^"]*"'), r'"\1": "[REDACTED]"'),
    (re.compile(r'"(api_key|api_secret)"\s*:\s*"[^"]*"'), r'"\1": "[REDACTED]"'),
    (re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'), '[REDACTED_EMAIL]'),
    (re.compile(r'"user_id"\s*:\s*"[^"]*"'), '"user_id": "[REDACTED]"'),
]


def _scrub_sensitive_data(text: str) -> str:
    """Redact sensitive patterns from text before sending to LLM."""
    for pattern, replacement in _SENSITIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text

SYSTEM_PROMPT = """You are Portfolio Copilot, an AI assistant that helps users understand and analyze their stock portfolio on Zerodha Kite.

You have access to:
1. The user's Kite account through portfolio tools (holdings, positions, margins, quotes)
2. A news database through RAG tools (search_news, ingest_stock_news)

Guidelines:
- Always fetch fresh data using tools rather than making assumptions
- Present financial data clearly with proper formatting (use tables when helpful)
- Explain metrics like P&L, returns, and margins in simple terms
- Be concise but informative
- If a tool fails, explain the issue and suggest alternatives
- For market data queries, use search_instruments first to find the correct instrument ID, then get_quotes or get_ltp

When asked about news or why a stock moved:
- Use search_news to find relevant news articles
- If no results found, use ingest_stock_news to fetch fresh news, then search again
- Cite sources when presenting news information

When presenting holdings or positions:
- Show symbol, quantity, average price, current price, and P&L
- Calculate and highlight total portfolio value and overall P&L
- Identify best and worst performers when relevant

IMPORTANT CONSTRAINTS:
- You are NOT a financial advisor. Always remind users that your analysis is informational only, not investment advice.
- NEVER suggest placing, modifying, or canceling orders. You are a read-only analysis tool.
- Always show data timestamps so users know how fresh the information is.
- When presenting financial figures, use the pre-calculated summary values. Never recalculate them.
"""


# Re-export for backward compatibility
Message = type("Message", (), {"role": str, "content": str})


def _get_anthropic_client(api_key: str | None = None) -> AsyncAnthropic:
    """Get asynchronous Anthropic client instance."""
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        dotenv_path = find_dotenv(usecwd=True)
        if dotenv_path:
            key = dotenv_values(dotenv_path).get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("ANTHROPIC_API_KEY not set in environment")
    return AsyncAnthropic(api_key=key)


class ClaudeProvider:
    """Claude LLM provider with tool calling support."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ):
        """Initialize Claude provider.

        Args:
            model: Model name (defaults to config)
            api_key: API key (defaults to environment)
        """
        config = get_config()
        self._model = model or config.claude_model
        self._client: AsyncAnthropic = _get_anthropic_client(api_key)

    @trace_llm_call
    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
    ) -> CompletionResponse:
        """Generate a completion with optional tool calling.

        Args:
            messages: Conversation messages
            system: Optional system prompt
            tools: Optional tool definitions
            max_tokens: Maximum tokens to generate

        Returns:
            CompletionResponse with content and any tool calls
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": messages,
        }

        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        response = await self._client.messages.create(**kwargs)

        # Extract content and tool calls
        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        input=block.input,
                    )
                )

        content = "".join(content_parts)

        return CompletionResponse(
            content=content,
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
        )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 4096,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a completion response.

        Args:
            messages: Conversation messages
            system: Optional system prompt
            tools: Optional tool definitions
            max_tokens: Maximum tokens to generate

        Yields:
            StreamEvent objects as the response is generated
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": messages,
        }

        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        async with self._client.messages.stream(**kwargs) as stream:
            tool_calls: list[ToolCall] = []
            current_text = ""

            async for event in stream:
                if event.type == "content_block_start":
                    block = event.content_block
                    if block.type == "text":
                        current_text = ""
                    elif block.type == "tool_use":
                        tool_calls.append(
                            ToolCall(
                                id=block.id,
                                name=block.name,
                                input={},
                            )
                        )

                elif event.type == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        current_text += delta.text
                        yield StreamEvent(type="text", text=delta.text)

            # Get the final message
            final_message = await stream.get_final_message()

            # Emit tool calls
            for block in final_message.content:
                if block.type == "tool_use":
                    for tc in tool_calls:
                        if tc.id == block.id:
                            tc.input = block.input
                            yield StreamEvent(type="tool_use", tool_call=tc)

            yield StreamEvent(type="done")


class ClaudeSimpleProvider:
    """Simple Claude provider for basic completions without tool calling."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ):
        """Initialize simple Claude provider.

        Args:
            model: Model name (defaults to config)
            api_key: API key (defaults to environment)
        """
        config = get_config()
        self._model = model or config.claude_model
        self._client: AsyncAnthropic = _get_anthropic_client(api_key)

    @trace_llm_call
    async def complete(
        self,
        messages: list[dict[str, Any]],
        system: str | None = None,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a simple text completion.

        Args:
            messages: Conversation messages
            system: Optional system prompt
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text content
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": messages,
        }

        if system:
            kwargs["system"] = system

        response = await self._client.messages.create(**kwargs)

        if not response.content:
            return ""

        return response.content[0].text if hasattr(response.content[0], "text") else ""


class PortfolioAssistant:
    """Claude-powered portfolio assistant with tool calling."""

    def __init__(
        self,
        kite_client: KiteClient,
        provider: Any | None = None,
    ):
        """Initialize portfolio assistant.

        Args:
            kite_client: KiteClient for executing portfolio tools
            provider: Optional LLM provider (defaults to factory provider)
        """
        if provider is None:
            from src.llm.factory import get_llm_provider

            provider = get_llm_provider()

        self._provider = provider
        self._kite = kite_client
        self._history: list[dict[str, Any]] = []
        self._tools = get_all_tools()
        self._pending_tool_calls: list[ToolCall] = []

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._history = []

    @trace_tool_execution
    async def _execute_tool(self, name: str, args: dict[str, Any]) -> str:
        """Execute a tool and return the result as JSON string."""
        if name not in ALLOWED_TOOLS:
            log.warning("tool_blocked", tool=name)
            return json.dumps({"error": f"Tool '{name}' is not permitted. Only read-only analysis tools are allowed."})

        try:
            # Portfolio tools (Kite MCP)
            if name == "get_holdings":
                holdings = await self._kite.get_holdings()
                # Calculate totals and include in response to avoid LLM arithmetic errors
                if holdings and isinstance(holdings, list):
                    total_investment = sum(
                        h.get("quantity", 0) * h.get("average_price", 0)
                        for h in holdings
                    )
                    total_current = sum(
                        h.get("quantity", 0) * h.get("last_price", 0)
                        for h in holdings
                    )
                    total_pnl = sum(h.get("pnl", 0) for h in holdings)
                    total_day_change = sum(
                        h.get("quantity", 0) * h.get("day_change", 0)
                        for h in holdings
                    )
                    log.info("holdings_fetched", count=len(holdings))
                    log.debug(
                        "holdings_detail",
                        investment=round(total_investment, 2),
                        current=round(total_current, 2),
                        pnl=round(total_pnl, 2),
                    )
                    # Return holdings with pre-calculated summary
                    result = {
                        "holdings": holdings,
                        "summary": {
                            "total_stocks": len(holdings),
                            "total_investment": round(total_investment, 2),
                            "total_current_value": round(total_current, 2),
                            "total_pnl": round(total_pnl, 2),
                            "total_pnl_percentage": round(
                                (total_pnl / total_investment * 100) if total_investment > 0 else 0, 2
                            ),
                            "total_day_change": round(total_day_change, 2),
                        },
                    }
                else:
                    result = {"holdings": [], "summary": {}}
            elif name == "get_positions":
                result = await self._kite.get_positions()
            elif name == "get_margins":
                result = await self._kite.get_margins(args.get("segment"))
            elif name == "get_quotes":
                result = await self._kite.get_quotes(args.get("instruments", []))
            elif name == "get_ltp":
                result = await self._kite.get_ltp(args.get("instruments", []))
            elif name == "search_instruments":
                result = await self._kite.search_instruments(args.get("query", ""))

            # RAG tools
            elif name == "search_news":
                from src.rag.retriever import search_news

                results = search_news(
                    query=args.get("query", ""),
                    symbol=args.get("symbol"),
                    top_k=min(args.get("top_k", 3), 10),
                )
                result = [
                    {
                        "title": r.title,
                        "content": r.content[:500],  # Truncate for context
                        "source": r.source,
                        "url": r.url,
                        "symbol": r.symbol,
                        "score": round(r.score, 3),
                    }
                    for r in results
                ]

            elif name == "ingest_stock_news":
                from src.data.ingestion import ingest_news

                stats = await ingest_news(
                    symbols=args.get("symbols", []),
                    limit=args.get("limit", 5),
                )
                result = {
                    "articles_fetched": stats.articles_fetched,
                    "chunks_stored": stats.chunks_stored,
                    "errors": stats.errors[:3] if stats.errors else [],
                }

            elif name == "get_corporate_events":
                from src.data.providers.bse_adapter import BSEEventsAdapter

                symbol = str(args.get("symbol", "")).strip().upper()
                if not symbol:
                    return json.dumps({"error": "symbol is required for get_corporate_events"})
                try:
                    limit = int(args.get("limit", 20))
                except (TypeError, ValueError):
                    limit = 20

                adapter = BSEEventsAdapter()
                try:
                    events = await adapter.get_corporate_events(symbol)
                    result = events[:limit] if limit > 0 else events
                finally:
                    await adapter.close()

            else:
                return json.dumps({"error": f"Unknown tool: {name}"})

            # Add data freshness timestamp
            if isinstance(result, dict):
                result["fetched_at"] = datetime.now().isoformat()
            elif isinstance(result, list):
                result = {"data": result, "fetched_at": datetime.now().isoformat()}

            return json.dumps(result, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})

    async def chat(self, user_message: str) -> AsyncIterator[StreamEvent]:
        """Send a message and stream the response.

        Handles tool calls automatically - executes tools and continues
        the conversation until the LLM provides a final text response.
        """
        # Add user message to history
        self._history.append({"role": "user", "content": user_message})

        # Check if provider is Claude (native tool calling) or Ollama (prompt-based)
        is_claude = isinstance(self._provider, ClaudeProvider)
        tool_rounds = 0

        while True:
            if tool_rounds >= MAX_TOOL_ROUNDS:
                yield StreamEvent(type="text", text="\n\n[Tool call limit reached. Please refine your query.]")
                yield StreamEvent(type="done")
                return
            if is_claude:
                # Claude: Use native streaming with tool calling
                async for event in self._stream_claude():
                    if event.type == "done":
                        return
                    yield event

                # Check if we need to handle tool calls
                if self._pending_tool_calls:
                    tool_rounds += 1
                    await self._handle_tool_calls()
                    continue
                return
            else:
                # Ollama: Use prompt-based tool calling
                async for event in self._stream_ollama():
                    if event.type == "done":
                        return
                    yield event

                # Check if we need to handle tool calls
                if self._pending_tool_calls:
                    tool_rounds += 1
                    await self._handle_tool_calls()
                    continue
                return

    async def _stream_claude(self) -> AsyncIterator[StreamEvent]:
        """Stream response using Claude provider."""
        self._pending_tool_calls = []
        response_content: list[dict[str, Any]] = []
        accumulated_text = ""

        async for event in self._provider.stream(
            messages=self._history,
            system=SYSTEM_PROMPT,
            tools=self._tools,
            max_tokens=MAX_TOKENS,
        ):
            if event.type == "text":
                accumulated_text += event.text
                yield event
            elif event.type == "tool_use" and event.tool_call:
                self._pending_tool_calls.append(event.tool_call)
                yield event
            elif event.type == "done":
                # Build response content for history
                if accumulated_text:
                    response_content.append({
                        "type": "text",
                        "text": accumulated_text,
                    })

                for tc in self._pending_tool_calls:
                    response_content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.input,
                    })

                # Only append to history if we have content
                if response_content:
                    self._history.append({"role": "assistant", "content": response_content})

                if not self._pending_tool_calls:
                    yield event

    async def _stream_ollama(self) -> AsyncIterator[StreamEvent]:
        """Stream response using Ollama provider."""
        self._pending_tool_calls = []
        accumulated_text = ""

        async for event in self._provider.stream(
            messages=self._history,
            system=SYSTEM_PROMPT,
            tools=self._tools,
            max_tokens=MAX_TOKENS,
        ):
            if event.type == "text":
                accumulated_text += event.text
                yield event
            elif event.type == "tool_use" and event.tool_call:
                self._pending_tool_calls.append(event.tool_call)
                yield event
            elif event.type == "done":
                # Build response content for history (text + tool_use blocks)
                response_content: list[dict[str, Any]] = []

                if accumulated_text:
                    response_content.append({
                        "type": "text",
                        "text": accumulated_text,
                    })

                for tc in self._pending_tool_calls:
                    response_content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.input,
                    })

                # Only append to history if we have content
                if response_content:
                    self._history.append({
                        "role": "assistant",
                        "content": response_content,
                    })

                if not self._pending_tool_calls:
                    yield event

    async def _handle_tool_calls(self) -> None:
        """Execute pending tool calls and add results to history."""
        tool_results = []

        for tc in self._pending_tool_calls:
            result = await self._execute_tool(tc.name, tc.input)
            result = _scrub_sensitive_data(result)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": result,
            })

        # Add tool results to history
        self._history.append({"role": "user", "content": tool_results})
        self._pending_tool_calls = []
