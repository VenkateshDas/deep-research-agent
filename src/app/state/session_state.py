"""Session state management for the research agent application."""

from __future__ import annotations

import uuid
import json
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
import threading

# Removed circular imports - simplified exception handling
from typing import Optional

class ResearchAgentError(Exception):
    """Base exception for research agent errors."""
    def __init__(self, message: str, **kwargs):
        super().__init__(message)
        self.message = message

class ErrorCategory:
    """Simple error categories."""
    UNKNOWN = "unknown"
    CONFIGURATION = "configuration"
    NETWORK = "network"
    STORAGE = "storage"

@dataclass
class ErrorContext:
    """Simple error context without circular dependency."""
    component: str = ""
    operation: str = ""
    input_parameters: Optional[dict] = None
from utils.logger import get_enhanced_logger


class SessionState(Enum):
    """Session lifecycle states."""
    CREATED = "created"
    ACTIVE = "active"
    PAUSED = "paused"
    ENDED = "ended"
    EXPIRED = "expired"
    ERROR = "error"


@dataclass
class SessionMetadata:
    """Metadata for session tracking."""
    session_id: str
    user_id: str
    thread_id: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_activity: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    state: SessionState = SessionState.CREATED
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Research-specific metadata
    query_count: int = 0
    total_tokens_used: int = 0
    successful_queries: int = 0
    failed_queries: int = 0

    # Performance metrics
    avg_response_time: float = 0.0
    total_session_duration: float = 0.0

    # Content tracking
    uploaded_files: List[str] = field(default_factory=list)
    knowledge_base_additions: List[str] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)

    # Image attachments for current conversation (path: mime_type)
    conversation_images: Dict[str, str] = field(default_factory=dict)
    
    def update_activity(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = datetime.utcnow()
        if self.state == SessionState.CREATED:
            self.state = SessionState.ACTIVE
    
    def is_expired(self) -> bool:
        """Check if session has expired."""
        if not self.expires_at:
            return False
        return datetime.utcnow() > self.expires_at
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary."""
        return asdict(self)


@dataclass
class Message:
    """Represents a chat message in a session."""
    id: str
    content: str
    role: str  # user, assistant, system
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary."""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data


class SessionStateError(ResearchAgentError):
    """Session state management error."""
    
    def __init__(self, message: str, session_id: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.UNKNOWN,  # Temporary category, will be replaced
            **kwargs
        )
        self.session_id = session_id


class SessionStateManager:
    """Manages session state with persistence and tracking."""
    
    def __init__(self, persist_path: Optional[str] = None):
        self.persist_path = Path(persist_path) if persist_path else Path("sessions")
        self.persist_path.mkdir(exist_ok=True)
        
        # In-memory session storage
        self._sessions: Dict[str, SessionMetadata] = {}
        self._messages: Dict[str, List[Message]] = {}
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Logger
        self.logger = get_enhanced_logger("session_manager")
        
        # Load existing sessions
        self._load_sessions()
        
        self.logger.info("Session state manager initialized", persist_path=str(self.persist_path))
    
    def create_session(
        self,
        user_id: str,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
        expires_hours: int = 24,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SessionMetadata:
        """
        Create a new session.
        
        Args:
            user_id: User identifier
            thread_id: Optional thread/conversation ID
            session_id: Optional session ID (generated if not provided)
            expires_hours: Hours until session expires
            ip_address: Client IP address
            user_agent: Client user agent
            metadata: Additional session metadata
            
        Returns:
            SessionMetadata for the created session
        """
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        expires_at = datetime.utcnow() + timedelta(hours=expires_hours)
        
        session_meta = SessionMetadata(
            session_id=session_id,
            user_id=user_id,
            thread_id=thread_id,
            ip_address=ip_address,
            user_agent=user_agent,
            expires_at=expires_at,
            state=SessionState.CREATED,
            metadata=metadata or {}
        )
        
        with self._lock:
            self._sessions[session_id] = session_meta
            self._messages[session_id] = []
        
        self._save_session(session_id)
        
        self.logger.info(
            "Session created",
            session_id=session_id,
            user_id=user_id,
            thread_id=thread_id,
            expires_at=expires_at.isoformat()
        )
        
        return session_meta
    
    def get_session(self, session_id: str) -> Optional[SessionMetadata]:
        """Get session metadata by ID."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                # Check if expired
                if session.is_expired():
                    self._expire_session(session_id)
                    return None
                
                session.update_activity()
                self._save_session(session_id)
                return session
            return None
    
    def add_message(
        self,
        session_id: str,
        content: str,
        role: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Message:
        """Add a message to a session."""
        message = Message(
            id=str(uuid.uuid4()),
            content=content,
            role=role,
            metadata=metadata or {}
        )
        
        with self._lock:
            if session_id not in self._sessions:
                raise SessionStateError(f"Session not found: {session_id}", session_id)
            
            self._messages[session_id].append(message)
            
            # Update session query count if it's a user message
            if role == "user":
                session = self._sessions[session_id]
                session.query_count += 1
                session.update_activity()
                self._save_session(session_id)
        
        self.logger.debug(
            "Message added to session",
            session_id=session_id,
            message_id=message.id,
            role=role,
            content_length=len(content)
        )
        
        return message
    
    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        offset: int = 0
    ) -> List[Message]:
        """Get messages for a session."""
        with self._lock:
            if session_id not in self._sessions:
                return []
            
            messages = self._messages.get(session_id, [])
            if limit:
                return messages[offset:offset + limit]
            return messages[offset:]
    
    def update_session_metrics(
        self,
        session_id: str,
        successful: bool = True,
        tokens_used: int = 0,
        response_time: float = 0.0
    ) -> bool:
        """Update session performance metrics."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            
            if successful:
                session.successful_queries += 1
            else:
                session.failed_queries += 1
            
            session.total_tokens_used += tokens_used
            
            # Update average response time
            if session.successful_queries > 0:
                current_avg = session.avg_response_time
                new_total = (current_avg * (session.successful_queries - 1)) + response_time
                session.avg_response_time = new_total / session.successful_queries
            
            session.update_activity()
            self._save_session(session_id)
            
            return True
    
    def end_session(self, session_id: str) -> bool:
        """End a session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            
            session.state = SessionState.ENDED
            session.update_activity()
            
            # Calculate total session duration
            session.total_session_duration = (session.last_activity - session.created_at).total_seconds()
            
            self._save_session(session_id)
            
            self.logger.info("Session ended", session_id=session_id)
            return True
    
    def pause_session(self, session_id: str) -> bool:
        """Pause a session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or session.state != SessionState.ACTIVE:
                return False
            
            session.state = SessionState.PAUSED
            session.update_activity()
            self._save_session(session_id)
            
            self.logger.info("Session paused", session_id=session_id)
            return True
    
    def resume_session(self, session_id: str) -> bool:
        """Resume a paused session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or session.state != SessionState.PAUSED:
                return False
            
            session.state = SessionState.ACTIVE
            session.update_activity()
            self._save_session(session_id)
            
            self.logger.info("Session resumed", session_id=session_id)
            return True
    
    def add_uploaded_file(self, session_id: str, filename: str) -> bool:
        """Add an uploaded file to session tracking."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            if filename not in session.uploaded_files:
                session.uploaded_files.append(filename)
                session.update_activity()
                self._save_session(session_id)
                self.logger.info("Tracked uploaded file", session_id=session_id, file_name=filename)
                return True
            return False

    def add_conversation_image(self, session_id: str, image_path: str, mime_type: str) -> bool:
        """Add an image to the current conversation."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            session.conversation_images[image_path] = mime_type
            session.update_activity()
            self._save_session(session_id)
            self.logger.info("Added conversation image", session_id=session_id, image_path=image_path, mime_type=mime_type)
            return True

    def get_conversation_images(self, session_id: str) -> Dict[str, str]:
        """Get all images for the current conversation."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return {}
            return dict(session.conversation_images)

    def clear_conversation_images(self, session_id: str) -> bool:
        """Clear all conversation images."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            session.conversation_images.clear()
            session.update_activity()
            self._save_session(session_id)
            self.logger.info("Cleared conversation images", session_id=session_id)
            return True

    def get_user_sessions(
        self,
        user_id: str,
        include_expired: bool = False,
        limit: Optional[int] = None
    ) -> List[SessionMetadata]:
        """Get all sessions for a user."""
        with self._lock:
            sessions = []
            
            for session in self._sessions.values():
                if session.user_id == user_id:
                    if include_expired or not session.is_expired():
                        sessions.append(session)
            
            # Sort by last activity (most recent first)
            sessions.sort(key=lambda s: s.last_activity, reverse=True)
            
            if limit:
                sessions = sessions[:limit]
            
            return sessions
    
    def cleanup_expired_sessions(self) -> int:
        """Clean up expired sessions."""
        cleaned_count = 0
        
        with self._lock:
            expired_ids = [
                session_id
                for session_id, session in self._sessions.items()
                if session.is_expired()
            ]
            
            for session_id in expired_ids:
                self._expire_session(session_id)
                cleaned_count += 1
        
        if cleaned_count > 0:
            self.logger.info(f"Cleaned up {cleaned_count} expired sessions")
        
        return cleaned_count
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session completely."""
        with self._lock:
            if session_id not in self._sessions:
                return False
            
            # Remove from memory
            del self._sessions[session_id]
            if session_id in self._messages:
                del self._messages[session_id]
            
            # Remove from disk
            session_file = self.persist_path / f"{session_id}.json"
            if session_file.exists():
                try:
                    session_file.unlink()
                except Exception as error:
                    self.logger.warning(
                        "Failed to delete session file",
                        session_id=session_id,
                        file=str(session_file),
                        error=str(error)
                    )
            
            self.logger.info("Session deleted", session_id=session_id)
            return True
    
    def get_session_statistics(self) -> Dict[str, Any]:
        """Get session statistics."""
        with self._lock:
            total_sessions = len(self._sessions)
            active_sessions = len([
                s for s in self._sessions.values()
                if s.state == SessionState.ACTIVE
            ])
            
            total_messages = sum(len(messages) for messages in self._messages.values())
            total_tokens_used = sum(s.total_tokens_used for s in self._sessions.values())
            total_queries = sum(s.query_count for s in self._sessions.values())
            
            return {
                "total_sessions": total_sessions,
                "active_sessions": active_sessions,
                "total_messages": total_messages,
                "total_tokens_used": total_tokens_used,
                "total_queries": total_queries,
                "avg_queries_per_session": total_queries / max(1, total_sessions),
                "sessions_by_state": {
                    state.value: len([
                        s for s in self._sessions.values() if s.state == state
                    ])
                    for state in SessionState
                }
            }
    
    def _expire_session(self, session_id: str) -> None:
        """Mark session as expired."""
        session = self._sessions.get(session_id)
        if session:
            session.state = SessionState.EXPIRED
            session.update_activity()
            self._save_session(session_id)
            self.logger.info("Session expired", session_id=session_id)
    
    def _save_session(self, session_id: str) -> None:
        """Save session to disk."""
        session_file = self.persist_path / f"{session_id}.json"
        
        try:
            with open(session_file, 'w') as f:
                json.dump(self._sessions[session_id].to_dict(), f, indent=2, default=str)
        except Exception as error:
            self.logger.error(
                "Failed to save session",
                session_id=session_id,
                error=str(error),
                exc_info=True
            )
    
    def _load_sessions(self) -> None:
        """Load existing sessions from disk."""
        try:
            for session_file in self.persist_path.glob("*.json"):
                try:
                    with open(session_file, 'r') as f:
                        data = json.load(f)
                    
                    # Reconstruct SessionMetadata with safe enum handling
                    raw_state = data.get("state", SessionState.CREATED.value)
                    state_str = str(raw_state)
                    if state_str.startswith("SessionState."):
                        state_str = state_str.split(".", 1)[1]
                    state_value = state_str.lower()

                    try:
                        state = SessionState(state_value)
                    except ValueError:
                        # Fallback to CREATED if invalid state
                        self.logger.warning(
                            "Invalid session state '%s', using CREATED",
                            state=str(raw_state),
                        )
                        state = SessionState.CREATED
                    
                    session_meta = SessionMetadata(
                        session_id=data["session_id"],
                        user_id=data["user_id"],
                        thread_id=data.get("thread_id"),
                        ip_address=data.get("ip_address"),
                        user_agent=data.get("user_agent"),
                        created_at=datetime.fromisoformat(data["created_at"]),
                        last_activity=datetime.fromisoformat(data["last_activity"]),
                        expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
                        state=state,
                        metadata=data.get("metadata", {}),
                        query_count=data.get("query_count", 0),
                        total_tokens_used=data.get("total_tokens_used", 0),
                        successful_queries=data.get("successful_queries", 0),
                        failed_queries=data.get("failed_queries", 0),
                        avg_response_time=data.get("avg_response_time", 0.0),
                        total_session_duration=data.get("total_session_duration", 0.0),
                        uploaded_files=data.get("uploaded_files", []),
                        knowledge_base_additions=data.get("knowledge_base_additions", []),
                        search_queries=data.get("search_queries", []),
                        conversation_images=data.get("conversation_images", {})
                    )
                    
                    self._sessions[session_meta.session_id] = session_meta
                    self._messages[session_meta.session_id] = []
                    
                except Exception as error:
                    self.logger.error(
                        "Failed to load session file",
                        file=str(session_file),
                        error=str(error)
                    )
                    
        except Exception as error:
            self.logger.error(
                "Failed to load sessions directory",
                path=str(self.persist_path),
                error=str(error)
            )


# Global session state manager instance
_session_manager: Optional[SessionStateManager] = None


def get_session_state_manager(persist_path: Optional[str] = None) -> SessionStateManager:
    """Get the global session state manager instance."""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionStateManager(persist_path)
    return _session_manager


def reset_session_state_manager() -> None:
    """Reset the global session state manager instance (useful for testing)."""
    global _session_manager
    _session_manager = None


# Export components
__all__ = [
    "SessionStateManager",
    "SessionMetadata", 
    "Message",
    "SessionState",
    "SessionStateError",
    "get_session_state_manager",
    "reset_session_state_manager"
]
