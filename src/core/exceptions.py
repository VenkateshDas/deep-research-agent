"""Enhanced error handling framework with structured exceptions and context management."""

from __future__ import annotations

import sys
import traceback
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Type, Union
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum


class ErrorSeverity(Enum):
    """Error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    """Error categories for classification."""
    CONFIGURATION = "configuration"
    NETWORK = "network"
    DATABASE = "database"
    SEARCH = "search"
    KNOWLEDGE_BASE = "knowledge_base"
    MODEL = "model"
    AUTHENTICATION = "authentication"
    VALIDATION = "validation"
    PROCESSING = "processing"
    SYSTEM = "system"
    UNKNOWN = "unknown"


@dataclass
class ErrorContext:
    """Context information for error tracking."""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    component: str = ""
    operation: str = ""
    input_parameters: Dict[str, Any] = field(default_factory=dict)
    state_snapshot: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_metadata(self, key: str, value: Any) -> None:
        """Add metadata to the error context."""
        self.metadata[key] = value


class ResearchAgentError(Exception):
    """Base exception for all research agent errors."""
    
    def __init__(
        self,
        message: str,
        category: ErrorCategory = ErrorCategory.UNKNOWN,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
        cause: Optional[Exception] = None,
        context: Optional[ErrorContext] = None,
        recoverable: bool = False,
        retry_after: Optional[int] = None,
        **kwargs
    ):
        self.message = message
        self.category = category
        self.severity = severity
        self.cause = cause
        self.context = context
        self.recoverable = recoverable
        self.retry_after = retry_after
        self.additional_context = kwargs
        super().__init__(self.message)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary representation."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "category": self.category.value,
            "severity": self.severity.value,
            "timestamp": self.context.timestamp.isoformat() if self.context else datetime.utcnow().isoformat(),
            "component": self.context.component if self.context else "",
            "operation": self.context.operation if self.context else "",
            "recoverable": self.recoverable,
            "retry_after": self.retry_after,
            "additional_context": self.additional_context,
            "traceback": traceback.format_exc() if self.__cause__ else None
        }


class ConfigurationError(ResearchAgentError):
    """Configuration-related errors."""
    
    def __init__(self, message: str, field_name: str = "", field_value: Any = None, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.CONFIGURATION,
            severity=ErrorSeverity.HIGH,
            **kwargs
        )
        self.field_name = field_name
        self.field_value = field_value


class SearchError(ResearchAgentError):
    """Search operation errors."""
    
    def __init__(self, message: str, query: str = "", search_type: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.SEARCH,
            severity=ErrorSeverity.MEDIUM,
            **kwargs
        )
        self.query = query
        self.search_type = search_type


class KnowledgeBaseError(ResearchAgentError):
    """Knowledge base operation errors."""
    
    def __init__(self, message: str, operation: str = "", document_id: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.KNOWLEDGE_BASE,
            severity=ErrorSeverity.HIGH,
            **kwargs
        )
        self.operation = operation
        self.document_id = document_id


class ModelError(ResearchAgentError):
    """Model/LLM operation errors."""
    
    def __init__(self, message: str, model_name: str = "", provider: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.MODEL,
            severity=ErrorSeverity.MEDIUM,
            **kwargs
        )
        self.model_name = model_name
        self.provider = provider


class DatabaseError(ResearchAgentError):
    """Database operation errors."""
    
    def __init__(self, message: str, operation: str = "", table_name: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.DATABASE,
            severity=ErrorSeverity.HIGH,
            **kwargs
        )
        self.operation = operation
        self.table_name = table_name


class NetworkError(ResearchAgentError):
    """Network operation errors."""
    
    def __init__(self, message: str, url: str = "", status_code: Optional[int] = None, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.NETWORK,
            severity=ErrorSeverity.MEDIUM,
            recoverable=True,
            **kwargs
        )
        self.url = url
        self.status_code = status_code


class ValidationError(ResearchAgentError):
    """Input validation errors."""
    
    def __init__(self, message: str, field_name: str = "", value: Any = None, **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.VALIDATION,
            severity=ErrorSeverity.HIGH,
            **kwargs
        )
        self.field_name = field_name
        self.value = value


class AuthenticationError(ResearchAgentError):
    """Authentication/authorization errors."""
    
    def __init__(self, message: str, auth_type: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.AUTHENTICATION,
            severity=ErrorSeverity.CRITICAL,
            **kwargs
        )
        self.auth_type = auth_type


class AgentExecutionError(ResearchAgentError):
    """Agent execution errors."""
    
    def __init__(self, message: str, query: str = "", session_id: str = "", **kwargs):
        super().__init__(
            message,
            category=ErrorCategory.PROCESSING,
            severity=ErrorSeverity.MEDIUM,
            recoverable=True,
            **kwargs
        )
        self.query = query
        self.session_id = session_id


class ErrorHandler:
    """Enhanced error handling with logging and context management."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.error_counts: Dict[ErrorCategory, int] = {}
        self.last_errors: List[Dict[str, Any]] = []
        self.max_error_history = 100
    
    def handle_error(
        self,
        error: Union[Exception, ResearchAgentError],
        context: Optional[ErrorContext] = None,
        reraise: bool = True,
        log_level: Optional[str] = None
    ) -> Optional[ResearchAgentError]:
        """
        Handle an error with enhanced logging and context.
        
        Args:
            error: The error to handle
            context: Additional context about the error
            reraise: Whether to re-raise the error
            log_level: Specific log level to use
            
        Returns:
            ResearchAgentError if the exception was converted, None otherwise
        """
        # Convert exception to ResearchAgentError if needed
        if isinstance(error, ResearchAgentError):
            handled_error = error
            if context and not error.context:
                error.context = context
        else:
            handled_error = self._convert_exception(error, context)
        
        # Update error tracking
        self._update_error_tracking(handled_error)
        
        # Determine log level
        if log_level is None:
            log_level = self._get_log_level(handled_error.severity)
        
        # Log the error
        self._log_error(handled_error, log_level)
        
        # Re-raise if requested
        if reraise and isinstance(handled_error, Exception):
            raise handled_error
        
        return handled_error
    
    def _convert_exception(
        self,
        error: Exception,
        context: Optional[ErrorContext] = None
    ) -> ResearchAgentError:
        """Convert standard exceptions to ResearchAgentError."""
        error_type = type(error).__name__
        message = str(error)
        
        # Create default context if none provided
        if context is None:
            context = ErrorContext()
        
        # Categorize the error
        category_map = {
            "ValueError": ErrorCategory.VALIDATION,
            "TypeError": ErrorCategory.VALIDATION,
            "KeyError": ErrorCategory.VALIDATION,
            "IndexError": ErrorCategory.VALIDATION,
            "AttributeError": ErrorCategory.VALIDATION,
            "ConnectionError": ErrorCategory.NETWORK,
            "TimeoutError": ErrorCategory.NETWORK,
            "FileNotFoundError": ErrorCategory.SYSTEM,
            "PermissionError": ErrorCategory.SYSTEM,
            "ImportError": ErrorCategory.SYSTEM,
            "ModuleNotFoundError": ErrorCategory.SYSTEM,
        }
        
        category = category_map.get(error_type, ErrorCategory.UNKNOWN)
        severity = ErrorSeverity.MEDIUM
        
        return ResearchAgentError(
            message=message,
            category=category,
            severity=severity,
            cause=error,
            context=context
        )
    
    def _get_log_level(self, severity: ErrorSeverity) -> str:
        """Map error severity to logging level."""
        level_map = {
            ErrorSeverity.LOW: "DEBUG",
            ErrorSeverity.MEDIUM: "WARNING",
            ErrorSeverity.HIGH: "ERROR",
            ErrorSeverity.CRITICAL: "CRITICAL"
        }
        return level_map.get(severity, "ERROR")
    
    def _log_error(self, error: ResearchAgentError, log_level: str) -> None:
        """Log the error with structured information."""
        log_data = {
            "error_type": error.__class__.__name__,
            "category": error.category.value,
            "severity": error.severity.value,
            "error_message": error.message,  # Renamed to avoid LogRecord conflict
            "component": error.context.component if error.context else "",
            "operation": error.context.operation if error.context else "",
            "recoverable": error.recoverable
        }
        
        if error.cause:
            log_data["cause"] = str(error.cause)
        
        if error.context:
            log_data["input_parameters"] = error.context.input_parameters
        
        # Format log message
        log_message = f"[{error.category.value.upper()}] {error.message}"
        if error.context and error.context.component:
            log_message += f" (component: {error.context.component})"
        
        # Log with appropriate level
        log_method = getattr(self.logger, log_level.lower())
        log_method(log_message, extra=log_data)
    
    def _update_error_tracking(self, error: ResearchAgentError) -> None:
        """Update error tracking statistics."""
        # Increment category count
        self.error_counts[error.category] = self.error_counts.get(error.category, 0) + 1
        
        # Add to recent errors history
        error_dict = error.to_dict()
        self.last_errors.append(error_dict)
        
        # Trim history if too large
        if len(self.last_errors) > self.max_error_history:
            self.last_errors = self.last_errors[-self.max_error_history:]
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get a summary of recent errors."""
        return {
            "total_errors": sum(self.error_counts.values()),
            "error_counts_by_category": {k.value: v for k, v in self.error_counts.items()},
            "recent_errors_count": len(self.last_errors),
            "last_errors": self.last_errors[-10:]  # Last 10 errors
        }
    
    def reset_error_tracking(self) -> None:
        """Reset error tracking statistics."""
        self.error_counts.clear()
        self.last_errors.clear()


# Global error handler instance
_error_handler: Optional[ErrorHandler] = None


def get_error_handler(logger: Optional[logging.Logger] = None) -> ErrorHandler:
    """Get the global error handler instance."""
    global _error_handler
    if _error_handler is None:
        _error_handler = ErrorHandler(logger)
    return _error_handler


def reset_error_handler() -> None:
    """Reset the global error handler instance."""
    global _error_handler
    _error_handler = None


@contextmanager
def error_context(
    component: str,
    operation: str,
    input_parameters: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    reraise: bool = True
):
    """
    Context manager for automatic error handling.
    
    Args:
        component: Component name where operation is occurring
        operation: Operation being performed
        input_parameters: Input parameters for the operation
        logger: Logger instance to use
        reraise: Whether to re-raise handled errors
    """
    context = ErrorContext(
        component=component,
        operation=operation,
        input_parameters=input_parameters or {}
    )
    
    error_handler = get_error_handler(logger)
    
    try:
        yield context
    except Exception as error:
        error_handler.handle_error(error, context, reraise=reraise)
        if not reraise:
            # If not re-raising, we need to log the exception info
            error_handler.logger.error(
                f"Error handled in {component}.{operation}: {error}",
                exc_info=True
            )


def handle_error(
    error: Union[Exception, ResearchAgentError],
    component: str = "",
    operation: str = "",
    reraise: bool = True,
    logger: Optional[logging.Logger] = None
) -> Optional[ResearchAgentError]:
    """
    Convenience function for error handling.
    
    Args:
        error: Error to handle
        component: Component name for context
        operation: Operation name for context
        reraise: Whether to re-raise the error
        logger: Logger instance to use
        
    Returns:
        ResearchAgentError if converted, None otherwise
    """
    context = None
    if component or operation:
        context = ErrorContext(component=component, operation=operation)
    
    error_handler = get_error_handler(logger)
    return error_handler.handle_error(error, context, reraise=reraise)


# Export commonly used exceptions for convenience
__all__ = [
    "ResearchAgentError",
    "ConfigurationError", 
    "SearchError",
    "KnowledgeBaseError",
    "ModelError",
    "DatabaseError",
    "NetworkError",
    "ValidationError",
    "AuthenticationError",
    "AgentExecutionError",
    "ErrorHandler",
    "ErrorContext",
    "ErrorCategory",
    "ErrorSeverity",
    "error_context",
    "handle_error",
    "get_error_handler"
]