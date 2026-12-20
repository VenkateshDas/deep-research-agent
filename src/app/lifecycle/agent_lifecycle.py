"""Agent initialization and lifecycle management."""

from __future__ import annotations

import logging
from typing import Any, Optional

import chainlit as cl

# Add src to path for imports
import sys
from pathlib import Path

# Go up to the src directory (agent-lifecycle.py is in src/app/lifecycle/)
src_path = Path(__file__).parent.parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Go up to the root level where agent module is
from agent.research_agent import ResearchAgent
from agent.mcp_manager import MultiMCPServerManager
from app.config import get_config
from utils.logger import get_enhanced_logger
from app.state.agent_state import get_agent_state_manager
from app.state.session_state import get_session_state_manager


class AgentLifecycleManager:
    """Manages agent initialization, lifecycle, and state."""
    
    def __init__(self):
        self.config = get_config()
        self.logger = get_enhanced_logger("agent_lifecycle")
        self.state_manager = get_agent_state_manager()
        self.session_manager = get_session_state_manager()
        self._agent: Optional[ResearchAgent] = None
    
    async def initialize_agent(self) -> ResearchAgent:
        """Initialize the research agent with configuration."""
        try:
            self.logger.info("Initializing research agent")
            
            # Create research agent instance
            agent = ResearchAgent(
                model_provider=self.config.model_provider.value,
                openrouter_api_key=self.config.openrouter_api_key,
                openrouter_base_url=self.config.openrouter_base_url,
                searxng_url=self.config.searxng_url,
                max_search_results=self.config.max_search_results,
                max_concurrent_scrapes=self.config.max_concurrent_scrapes,
                search_depth=self.config.search_depth,
                database_url=self.config.database_url,
                agno_db_url=self.config.agno_db_url,
                agno_db_schema=self.config.agno_db_schema,
                agno_pgvector_db_url=self.config.agno_pgvector_db_url,
                agno_pgvector_schema=self.config.agno_pgvector_schema,
                agno_pgvector_table=self.config.agno_pgvector_table,
            )
            
            self._agent = agent
            self.state_manager.set_agent(agent)
            
            self.logger.info("Research agent initialized successfully")
            return agent
            
        except Exception as error:
            self.logger.error("Failed to initialize research agent", error=str(error), exc_info=True)
            raise
    
    async def setup_session(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        thread_id: Optional[str] = None
    ) -> tuple[Optional[ResearchAgent], str]:
        """Setup or resume agent session."""
        try:
            # Get or create session
            if not session_id:
                # Create new session
                user_identifier = user_id or "anonymous"
                session_meta = self.session_manager.create_session(
                    user_id=user_identifier,
                    thread_id=thread_id
                )
                session_id = session_meta.session_id
            else:
                # Resume existing session
                session_meta = self.session_manager.get_session(session_id)
                if not session_meta:
                    user_identifier = user_id or "anonymous"
                    session_meta = self.session_manager.create_session(
                        user_id=user_identifier,
                        thread_id=thread_id,
                        session_id=session_id
                    )
                user_identifier = session_meta.user_id
            
            # Get or initialize agent
            agent = self.state_manager.agent
            if not agent:
                agent = await self.initialize_agent()
            
            # Setup MCP manager if enabled
            if self.config.enable_mcp:
                await self._setup_mcp_manager(agent, user_identifier)
            
            return agent, session_id
            
        except Exception as error:
            self.logger.error("Failed to setup session", error=str(error), exc_info=True)
            raise
    
    async def _setup_mcp_manager(self, agent: ResearchAgent, user_id: str) -> None:
        """Setup MCP manager for the agent."""
        try:
            mcp_manager = MultiMCPServerManager(
                on_toolkit_changed=agent.update_mcp_tools,
                logger_instance=self.logger.logger,
                timeout_seconds=self.config.mcp_timeout_seconds,
            )
            
            self.state_manager.set_mcp_manager(mcp_manager)
            
            self.logger.info("MCP manager initialized", timeout_seconds=self.config.mcp_timeout_seconds)
            
        except Exception as error:
            self.logger.warning("Failed to setup MCP manager", error=str(error))
            # Don't fail completely if MCP setup fails
    
    def get_session_identifier(self, session_id: Optional[str], user_id: Optional[str]) -> str:
        """Get session identifier for conversation persistence."""
        return session_id or user_id or "anonymous"
    
    def get_user_identifier(self) -> Optional[str]:
        """Get user identifier from Chainlit session."""
        chainlit_user = cl.user_session.get("user")
        if chainlit_user is not None:
            return getattr(chainlit_user, "id", None) or getattr(
                chainlit_user, "identifier", None
            )
        return None


# Global lifecycle manager instance
_lifecycle_manager: Optional[AgentLifecycleManager] = None


def get_agent_lifecycle_manager() -> AgentLifecycleManager:
    """Get the global agent lifecycle manager instance."""
    global _lifecycle_manager
    if _lifecycle_manager is None:
        _lifecycle_manager = AgentLifecycleManager()
    return _lifecycle_manager


async def initialize_agent_for_chat() -> ResearchAgent:
    """Initialize agent for a new chat session."""
    lifecycle_manager = get_agent_lifecycle_manager()
    return await lifecycle_manager.initialize_agent()


async def setup_agent_session(
    session_id: Optional[str] = None,
    user_id: Optional[str] = None
) -> tuple[ResearchAgent, str]:
    """Setup or resume agent session."""
    lifecycle_manager = get_agent_lifecycle_manager()
    return await lifecycle_manager.setup_session(session_id, user_id)
