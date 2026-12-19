#!/usr/bin/env python3
"""Streamlit web interface for Portfolio Copilot."""

from typing import Any

import streamlit as st
import structlog

from src.agents.orchestrator import AgentOrchestrator
from src.core.logging import setup_logging
from src.llm.claude import PortfolioAssistant
from src.mcp.kite_client import KiteClient
from src.ui.components.chat import render_chat, render_empty_chat_state
from src.ui.components.login import check_initial_login_status
from src.ui.components.sidebar import render_action_input_dialog, render_sidebar
from src.ui.components.suggested_prompts import render_suggested_prompts
from src.ui.utils.async_bridge import run_async
from src.ui.utils.session import SessionManager

# Page configuration
st.set_page_config(
    page_title="Portfolio Copilot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better appearance
st.markdown(
    """
    <style>
    /* Improve chat message styling */
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
    }

    /* Make buttons more consistent */
    .stButton > button {
        border-radius: 0.5rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

setup_logging()
log = structlog.get_logger()


@st.cache_resource
def get_kite_client() -> KiteClient:
    """Get or create a cached KiteClient instance.

    Uses st.cache_resource to maintain a single connection across reruns.
    """
    client = KiteClient()
    # Connect the client with a timeout
    try:
        run_async(client.connect(), timeout=15.0)
    except TimeoutError:
        # Connection timed out, return client anyway (will retry on use)
        log.exception("kite_connect_timeout")
    except Exception:
        # Connection failed, return client anyway (will retry on use)
        log.exception("kite_connect_failed")
    return client


@st.cache_resource
def get_assistant(_kite_client: KiteClient) -> PortfolioAssistant:
    """Get or create a cached PortfolioAssistant instance.

    Args:
        _kite_client: The Kite client (underscore prefix for cache key)
    """
    return PortfolioAssistant(_kite_client)


@st.cache_resource
def get_orchestrator(_kite_client: KiteClient) -> AgentOrchestrator:
    """Get or create a cached AgentOrchestrator instance.

    Args:
        _kite_client: The Kite client (underscore prefix for cache key)
    """
    return AgentOrchestrator(_kite_client)


def _render_pending_approvals(kite_client: KiteClient) -> None:
    """Render top-level Human-in-the-Loop approval cards for pending GTT proposals."""
    pending = SessionManager.get_pending_approvals()
    if not pending:
        return

    from langgraph.types import Command

    from src.agents.workflows.gtt_approval_workflow import create_gtt_approval_workflow
    from src.config.settings import get_settings
    from src.storage.sqlite_checkpointer import DurableSqliteSaver
    from src.ui.components.approval_drawer import render_approval_drawer

    st.markdown("### 🔔 Pending GTT Approvals")

    def _make_on_decision(thread_id: str) -> Any:
        """Build a decision handler bound to a specific thread_id.

        Using a factory avoids late-binding of the loop variable `tid`
        (all cards would otherwise resume the last iteration's thread).
        """

        def on_decision(decision: dict[str, Any]) -> None:
            settings = get_settings()
            saver = DurableSqliteSaver(settings.db_path)
            # Pass the live MCP client and settings through to execute_gtt_node —
            # without these, live (non-dry-run) resume raises GTTExecutionError
            # and dry-run audit writes land on hardcoded default paths.
            configurable: dict[str, Any] = {
                "thread_id": thread_id,
                "kite_client": kite_client,
                "settings": settings,
            }
            try:
                workflow = create_gtt_approval_workflow()
                graph = workflow.compile(checkpointer=saver)
                run_async(graph.ainvoke(Command(resume=decision), config={"configurable": configurable}))
                SessionManager.remove_pending_approval(thread_id)
                st.success(f"GTT decision '{decision.get('action')}' executed successfully.")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to process GTT decision: {exc}")
            finally:
                saver.close()

        return on_decision

    for item in list(pending):
        tid = item.get("thread_id", "")
        payload = item.get("payload", {})

        render_approval_drawer(
            interrupt_payload=payload,
            on_decision=_make_on_decision(tid),
            key_prefix=f"app_top_{tid}",
        )
    st.markdown("---")


def main() -> None:
    """Main entry point for the Streamlit app."""
    # Initialize session state
    SessionManager.initialize()

    # Get cached instances
    kite_client = get_kite_client()
    assistant = get_assistant(kite_client)
    orchestrator = get_orchestrator(kite_client)

    # Check initial login status (only on first load)
    if "initial_login_checked" not in st.session_state:
        check_initial_login_status(kite_client)
        st.session_state.initial_login_checked = True

    # Render sidebar
    render_sidebar(kite_client)

    # Top-level HITL approval drawer (surfaces scheduler or chat GTT proposals globally)
    _render_pending_approvals(kite_client)

    # Main content area
    _render_main_content(kite_client, assistant, orchestrator)


def _render_main_content(
    kite_client: KiteClient,
    assistant: PortfolioAssistant,
    orchestrator: AgentOrchestrator,
) -> None:
    """Render the main content area.

    Args:
        kite_client: The Kite MCP client
        assistant: The PortfolioAssistant
        orchestrator: The AgentOrchestrator
    """
    # Check if there's a pending action that needs input
    if st.session_state.get("pending_action"):
        render_action_input_dialog()
        return

    # Get chat history
    chat_history = SessionManager.get_chat_history()

    # Check for pending prompt first (from suggested prompts or empty state input)
    pending_prompt = SessionManager.get_pending_prompt()

    if not chat_history and not pending_prompt:
        # Show welcome message and suggestions for empty chat
        render_empty_chat_state()
        st.markdown("---")
        render_suggested_prompts()

        # Chat input for empty state
        user_input = st.chat_input("Ask about your portfolio...")
        if user_input:
            SessionManager.set_pending_prompt(user_input)
            st.rerun()
    else:
        # If we have a pending prompt, set it back for render_chat to process
        if pending_prompt:
            SessionManager.set_pending_prompt(pending_prompt)
        # Render chat interface (handles both history display and new queries)
        render_chat(kite_client, assistant, orchestrator)


if __name__ == "__main__":
    main()
