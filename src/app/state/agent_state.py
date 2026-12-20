"""State management system for the research agent application."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Callable, Set
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
from contextlib import contextmanager
from threading import Lock, RLock

# Removed circular import - handle_error will be implemented locally if needed
from typing import Optional

@dataclass
class ErrorContext:
    """Simple error context without circular dependency."""
    component: str = ""
    operation: str = ""
    input_parameters: Optional[dict] = None
from utils.logger import get_enhanced_logger


class StateChangeEvent(Enum):
    """Types of state change events."""
    AGENT_INITIALIZED = "agent_initialized"
    AGENT_UPDATED = "agent_updated"
    AGENT_RESET = "agent_reset"
    MCP_MANAGER_CONNECTED = "mcp_manager_connected"
    MCP_MANAGER_DISCONNECTED = "mcp_manager_disconnected"
    MCP_TOOLS_UPDATED = "mcp_tools_updated"
    SESSION_CREATED = "session_created"
    SESSION_ENDED = "session_ended"
    STATE_RESET = "state_reset"
    CONFIGURATION_UPDATED = "configuration_updated"


@dataclass
class SessionInfo:
    """Information about an active session."""
    session_id: str
    user_id: str
    thread_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_activity: datetime = field(default_factory=datetime.utcnow)
    active: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def update_activity(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert session info to dictionary."""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "active": self.active,
            "metadata": self.metadata,
            "duration_seconds": (datetime.utcnow() - self.created_at).total_seconds()
        }


@dataclass
class StateChange:
    """Represents a state change event."""
    event_type: StateChangeEvent
    timestamp: datetime = field(default_factory=datetime.utcnow)
    old_value: Any = None
    new_value: Any = None
    component: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class StateObserver:
    """Observer interface for state changes."""
    
    def on_state_change(self, state_change: StateChange) -> None:
        """Called when state changes."""
        pass


class AgentStateManager:
    """Manages application state with thread safety and observability."""
    
    def __init__(self):
        self._lock = RLock()  # Reentrant lock for nested operations
        self._agent: Any = None
        self._mcp_manager: Any = None
        self._mcp_tool_metadata: Dict[str, Any] = {}
        self._initialized: bool = False
        
        # State change tracking
        self._state_changes: List[StateChange] = []
        self._observers: Set[StateObserver] = set()
        self._max_history = 100
        
        # Session management
        self._sessions: Dict[str, SessionInfo] = {}
        self._active_sessions_lock = Lock()
        
        # Logger
        self.logger = get_enhanced_logger("state_manager")
        
        self.logger.info("Agent state manager initialized")
    
    @property
    def agent(self) -> Optional[Any]:
        """Get current agent instance."""
        with self._lock:
            return self._agent
    
    @property
    def mcp_manager(self) -> Optional[Any]:
        """Get current MCP manager instance."""
        with self._lock:
            return self._mcp_manager
    
    @property
    def mcp_tool_metadata(self) -> Dict[str, Any]:
        """Get MCP tool metadata."""
        with self._lock:
            return self._mcp_tool_metadata.copy()
    
    @property
    def is_initialized(self) -> bool:
        """Check if the agent state is initialized."""
        with self._lock:
            return self._initialized
    
    def set_agent(self, agent: Optional[Any]) -> None:
        """Set the agent instance with state change tracking."""
        old_agent = None
        
        with self._lock:
            old_agent = self._agent
            self._agent = agent
            self._initialized = agent is not None
        
        # Notify observers of agent change
        self._notify_state_change(
            StateChangeEvent.AGENT_UPDATED if old_agent else StateChangeEvent.AGENT_INITIALIZED,
            old_value=old_agent,
            new_value=agent,
            component="research_agent"
        )
        
        self.logger.info(
            "Agent instance updated",
            has_agent=agent is not None,
            was_initialized=self._initialized
        )
    
    def set_mcp_manager(self, mcp_manager: Optional[Any]) -> None:
        """Set the MCP manager instance."""
        old_manager = None
        
        with self._lock:
            old_manager = self._mcp_manager
            self._mcp_manager = mcp_manager
        
        # Notify observers of MCP manager change
        event_type = (
            StateChangeEvent.MCP_MANAGER_DISCONNECTED 
            if mcp_manager is None 
            else StateChangeEvent.MCP_MANAGER_CONNECTED
        )
        
        self._notify_state_change(
            event_type,
            old_value=old_manager,
            new_value=mcp_manager,
            component="mcp_manager"
        )
        
        self.logger.info(
            "MCP manager instance updated",
            has_manager=mcp_manager is not None
        )
    
    def update_mcp_tool_metadata(self, tool_name: str, metadata: Dict[str, Any]) -> None:
        """Update MCP tool metadata."""
        with self._lock:
            old_metadata = self._mcp_tool_metadata.get(tool_name, {})
            self._mcp_tool_metadata[tool_name] = metadata
        
        self._notify_state_change(
            StateChangeEvent.MCP_TOOLS_UPDATED,
            old_value=old_metadata,
            new_value=metadata,
            component="mcp_tools",
            metadata={"tool_name": tool_name}
        )
        
        self.logger.debug(
            "MCP tool metadata updated",
            tool_name=tool_name,
            metadata_keys=list(metadata.keys())
        )
    
    def add_observer(self, observer: StateObserver) -> None:
        """Add a state change observer."""
        with self._lock:
            self._observers.add(observer)
        self.logger.debug("State observer added", observer_type=type(observer).__name__)
    
    def remove_observer(self, observer: StateObserver) -> None:
        """Remove a state change observer."""
        with self._lock:
            self._observers.discard(observer)
        self.logger.debug("State observer removed", observer_type=type(observer).__name__)
    
    def _notify_state_change(
        self,
        event_type: StateChangeEvent,
        old_value: Any = None,
        new_value: Any = None,
        component: str = "",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Notify all observers of state changes."""
        state_change = StateChange(
            event_type=event_type,
            old_value=old_value,
            new_value=new_value,
            component=component,
            metadata=metadata or {}
        )
        
        with self._lock:
            # Add to history
            self._state_changes.append(state_change)
            
            # Trim history if too large
            if len(self._state_changes) > self._max_history:
                self._state_changes = self._state_changes[-self._max_history:]
        
        # Notify observers
        for observer in self._observers:
            try:
                observer.on_state_change(state_change)
            except Exception as error:
                self.logger.error(
                    "Error notifying state observer",
                    observer_type=type(observer).__name__,
                    error=str(error),
                    exc_info=True
                )
    
    def get_state_history(self, limit: int = 10) -> List[StateChange]:
        """Get recent state changes."""
        with self._lock:
            return self._state_changes[-limit:]
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get a summary of current state."""
        with self._lock:
            return {
                "initialized": self._initialized,
                "has_agent": self._agent is not None,
                "has_mcp_manager": self._mcp_manager is not None,
                "mcp_tools_count": len(self._mcp_tool_metadata),
                "active_sessions_count": len([
                    s for s in self._sessions.values() if s.active
                ]),
                "state_changes_count": len(self._state_changes),
                "last_state_change": (
                    self._state_changes[-1].timestamp.isoformat()
                    if self._state_changes else None
                )
            }
    
    def reset_state(self) -> None:
        """Reset all application state."""
        with self._lock:
            self._agent = None
            self._mcp_manager = None
            self._mcp_tool_metadata.clear()
            self._initialized = False
        
        self._notify_state_change(
            StateChangeEvent.STATE_RESET,
            component="state_manager"
        )
        
        self.logger.info("Application state reset")
    
    # Session Management Methods
    
    def create_session(
        self,
        session_id: str,
        user_id: str,
        thread_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SessionInfo:
        """Create a new session."""
        session = SessionInfo(
            session_id=session_id,
            user_id=user_id,
            thread_id=thread_id,
            metadata=metadata or {}
        )
        
        with self._active_sessions_lock:
            self._sessions[session_id] = session
        
        self._notify_state_change(
            StateChangeEvent.SESSION_CREATED,
            new_value=session,
            component="session_manager",
            metadata={"session_id": session_id, "user_id": user_id}
        )
        
        self.logger.info(
            "Session created",
            session_id=session_id,
            user_id=user_id,
            thread_id=thread_id
        )
        
        return session
    
    def get_session(self, session_id: str) -> Optional[SessionInfo]:
        """Get session information by ID."""
        with self._active_sessions_lock:
            session = self._sessions.get(session_id)
            if session and session.active:
                session.update_activity()
            return session
    
    def update_activity(self, session_id: str) -> bool:
        """Update session activity timestamp."""
        with self._active_sessions_lock:
            session = self._sessions.get(session_id)
            if session and session.active:
                session.update_activity()
                return True
            return False
    
    def end_session(self, session_id: str) -> bool:
        """End a session."""
        with self._active_sessions_lock:
            session = self._sessions.get(session_id)
            if session:
                session.active = False
                session.update_activity()
                
                self._notify_state_change(
                    StateChangeEvent.SESSION_ENDED,
                    old_value=session,
                    component="session_manager",
                    metadata={"session_id": session_id}
                )
                
                self.logger.info("Session ended", session_id=session_id)
                return True
            return False
    
    def get_active_sessions(self) -> List[SessionInfo]:
        """Get all active sessions."""
        with self._active_sessions_lock:
            return [session for session in self._sessions.values() if session.active]
    
    def cleanup_expired_sessions(self, max_age_hours: int = 24) -> int:
        """Clean up expired sessions."""
        cutoff_time = datetime.utcnow() - timedelta(hours=max_age_hours)
        cleaned_count = 0
        
        with self._active_sessions_lock:
            expired_sessions = [
                session_id 
                for session_id, session in self._sessions.items()
                if session.active and session.last_activity < cutoff_time
            ]
            
            for session_id in expired_sessions:
                session = self._sessions[session_id]
                session.active = False
                cleaned_count += 1
                
                self.logger.info("Expired session cleaned up", session_id=session_id)
        
        if cleaned_count > 0:
            self.logger.info(f"Cleaned up {cleaned_count} expired sessions")
        
        return cleaned_count


# Global state manager instance
_state_manager: Optional[AgentStateManager] = None


def get_agent_state_manager() -> AgentStateManager:
    """Get the global agent state manager instance."""
    global _state_manager
    if _state_manager is None:
        _state_manager = AgentStateManager()
    return _state_manager


def reset_agent_state_manager() -> None:
    """Reset the global agent state manager instance (useful for testing)."""
    global _state_manager
    _state_manager = None


@contextmanager
def agent_state_context(operation: str, **context):
    """
    Context manager for operations that need agent state access.
    
    Args:
        operation: Operation being performed
        **context: Additional context information
    """
    state_manager = get_agent_state_manager()
    
    try:
        with state_manager._lock:  # Ensure we have state access
            yield state_manager
    except Exception as error:
        error_context = ErrorContext(
            component="state_manager",
            operation=operation,
            input_parameters=context
        )
        # Simple error handling without circular dependency
        self.logger.error(f"Error in state manager operation '{operation}': {error}", exc_info=True)
        raise


# Export components
__all__ = [
    "AgentStateManager",
    "SessionInfo",
    "StateChange",
    "StateObserver",
    "StateChangeEvent",
    "get_agent_state_manager",
    "reset_agent_state_manager",
    "agent_state_context"
]