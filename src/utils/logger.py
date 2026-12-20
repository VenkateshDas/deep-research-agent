"""Enhanced logging system with structured logging and performance monitoring."""

from __future__ import annotations

import sys
import logging
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union
from datetime import datetime
from dataclasses import dataclass, field
from contextlib import contextmanager
from threading import Lock
from functools import wraps

# Removed circular import to core.exceptions
from typing import Optional, Any
from dataclasses import dataclass

@dataclass
class ErrorContext:
    """Simple error context without circular dependency."""
    component: str = ""
    operation: str = ""
    input_parameters: Optional[dict] = None


@dataclass
class LogEntry:
    """Structured log entry for enhanced logging."""
    timestamp: datetime
    level: str
    logger_name: str
    message: str
    module: str
    function: str
    line_number: int
    thread_id: int
    context: Dict[str, Any] = field(default_factory=dict)
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    error_info: Optional[Dict[str, Any]] = None


class StructuredFormatter(logging.Formatter):
    """Formatter that outputs structured JSON logs."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON."""
        # Extract structured data
        log_data = {
            "timestamp": datetime.utcfromtimestamp(record.created).isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "thread": record.thread,
        }
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info)
            }
        
        # Add extra fields
        for key, value in record.__dict__.items():
            if key not in {'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                          'filename', 'module', 'lineno', 'funcName', 'created', 'msecs',
                          'relativeCreated', 'thread', 'threadName', 'processName',
                          'process', 'message', 'exc_info', 'exc_text', 'stack_info'}:
                log_data[key] = value
        
        return json.dumps(log_data, default=str)


class PerformanceLogger:
    """Logger for performance metrics and monitoring."""
    
    def __init__(self, logger_name: str = "performance"):
        self.logger = logging.getLogger(logger_name)
        self.metrics: Dict[str, list] = {}
        self.lock = Lock()
    
    def record_metric(self, name: str, value: float, context: Optional[Dict[str, Any]] = None) -> None:
        """Record a performance metric."""
        with self.lock:
            if name not in self.metrics:
                self.metrics[name] = []
            
            metric_data = {
                "timestamp": datetime.utcnow().isoformat(),
                "value": value,
                "context": context or {}
            }
            self.metrics[name].append(metric_data)
            
            # Keep only last 1000 entries per metric
            if len(self.metrics[name]) > 1000:
                self.metrics[name] = self.metrics[name][-1000:]
        
        # Log the metric
        self.logger.info(
            f"Performance metric: {name} = {value}",
            extra={
                "metric_name": name,
                "metric_value": value,
                "metric_context": context
            }
        )
    
    def get_metrics_summary(self, name: str) -> Optional[Dict[str, Any]]:
        """Get summary statistics for a metric."""
        with self.lock:
            if name not in self.metrics:
                return None
            
            values = [m["value"] for m in self.metrics[name]]
            
            if not values:
                return None
            
            return {
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
                "latest": values[-1],
                "first_timestamp": self.metrics[name][0]["timestamp"],
                "last_timestamp": self.metrics[name][-1]["timestamp"]
            }
    
    def get_all_metrics_summary(self) -> Dict[str, Any]:
        """Get summary for all metrics."""
        summary = {}
        with self.lock:
            for name in self.metrics:
                summary[name] = self.get_metrics_summary(name)
        return summary


class ContextLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that funnels arbitrary kwargs into structured extras."""

    _RESERVED_KWARGS = {"exc_info", "stack_info", "stacklevel", "extra"}

    def process(self, msg, kwargs):
        if isinstance(self.extra, dict):
            extra_dict: Dict[str, Any] = dict(self.extra)
        else:
            extra_dict = dict(self.extra)  # type: ignore[arg-type]

        extra = kwargs.pop("extra", None)
        if extra is not None:
            if isinstance(extra, dict):
                extra_dict.update(extra)
            else:
                extra_dict.update(dict(extra))  # type: ignore[arg-type]

        context_keys = [key for key in list(kwargs.keys()) if key not in self._RESERVED_KWARGS]
        for key in context_keys:
            extra_dict[key] = kwargs.pop(key)

        if extra_dict:
            kwargs["extra"] = extra_dict

        return msg, kwargs


class EnhancedLogger:
    """Enhanced logger with structured logging and performance monitoring."""
    
    def __init__(self, name: str, level: Union[str, int] = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.performance_logger = PerformanceLogger(f"{name}.performance")
        self._setup_handlers()
    
    def _setup_handlers(self) -> None:
        """Setup logging handlers."""
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler with structured format
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.logger.level)
        
        # Use structured formatter for console in production, simple format in development
        if hasattr(sys.stdout, 'isatty') and sys.stdout.isatty():
            # Development mode - human readable
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        else:
            # Production mode - structured JSON
            formatter = StructuredFormatter()
        
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler for structured logs
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        file_handler = logging.FileHandler(log_dir / f"{self.logger.name}.log")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredFormatter())
        self.logger.addHandler(file_handler)
        
        # Error file handler
        error_handler = logging.FileHandler(log_dir / f"{self.logger.name}.error.log")
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(StructuredFormatter())
        self.logger.addHandler(error_handler)
    
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message with context."""
        self._log_with_context(logging.DEBUG, message, kwargs)
    
    def info(self, message: str, **kwargs) -> None:
        """Log info message with context."""
        self._log_with_context(logging.INFO, message, kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message with context."""
        self._log_with_context(logging.WARNING, message, kwargs)
    
    def error(self, message: str, exc_info=None, **kwargs) -> None:
        """Log error message with context."""
        if exc_info:
            # Handle exc_info separately from extra context
            self.logger.error(message, exc_info=exc_info, extra=kwargs)
        else:
            self._log_with_context(logging.ERROR, message, kwargs)
    
    def critical(self, message: str, **kwargs) -> None:
        """Log critical message with context."""
        self._log_with_context(logging.CRITICAL, message, kwargs)
    
    def exception(self, message: str, **kwargs) -> None:
        """Log exception with traceback."""
        self.logger.error(message, exc_info=True, extra=kwargs)
    
    def _log_with_context(self, level: int, message: str, context: Dict[str, Any]) -> None:
        """Log message with additional context."""
        # Add caller information with safe names to avoid LogRecord conflicts
        import inspect
        frame = inspect.currentframe()
        if frame:
            caller_frame = frame.f_back
            if caller_frame:
                context["_module"] = caller_frame.f_code.co_filename
                context["_function"] = caller_frame.f_code.co_name
                context["_line"] = caller_frame.f_lineno
        
        self.logger.log(level, message, extra=context)
    
    def log_performance(self, operation: str, duration: float, **context) -> None:
        """Log performance metrics."""
        self.performance_logger.record_metric(operation, duration, context)
        
        # Log if operation is slow
        if duration > 5.0:  # More than 5 seconds
            self.warning(
                f"Slow operation detected: {operation} took {duration:.2f}s",
                operation=operation,
                duration=duration,
                **context
            )
    
    def log_error_with_context(self, error: Exception, operation: str, **context) -> None:
        """Log error with comprehensive context."""
        error_context = {
            "operation": operation,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": datetime.utcnow().isoformat(),
            **context
        }
        
        self.error(f"Error in {operation}: {error}", **error_context)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance metrics summary."""
        return self.performance_logger.get_all_metrics_summary()


# Global performance logger
_performance_logger: Optional[PerformanceLogger] = None


def get_performance_logger(logger_name: str = "performance") -> PerformanceLogger:
    """Get the global performance logger."""
    global _performance_logger
    if _performance_logger is None:
        _performance_logger = PerformanceLogger(logger_name)
    return _performance_logger


def performance_monitor(
    operation_name: Optional[str] = None,
    log_slow_operations: bool = True,
    slow_threshold: float = 5.0
):
    """
    Decorator for automatic performance monitoring.
    
    Args:
        operation_name: Name for the operation (defaults to function name)
        log_slow_operations: Whether to log slow operations
        slow_threshold: Threshold in seconds for slow operations
    """
    def decorator(func):
        name = operation_name or f"{func.__module__}.{func.__name__}"
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            performance_logger = get_performance_logger()
            
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                
                # Record performance metric
                performance_logger.record_metric(
                    name,
                    duration,
                    {
                        "function": func.__name__,
                        "args_count": len(args),
                        "kwargs_count": len(kwargs),
                        "success": True
                    }
                )
                
                return result
                
            except Exception as error:
                duration = time.time() - start_time
                
                # Record error performance
                performance_logger.record_metric(
                    name,
                    duration,
                    {
                        "function": func.__name__,
                        "error": True,
                        "error_type": type(error).__name__
                    }
                )
                
                # Log error
                logger = get_enhanced_logger(func.__module__)
                logger.error(f"Error in {name}: {error}", exc_info=True)
                
                raise
        
        return wrapper
    return decorator


# Global enhanced logger cache
_enhanced_loggers: Dict[str, EnhancedLogger] = {}


def get_enhanced_logger(name: str, level: Union[str, int] = logging.INFO) -> EnhancedLogger:
    """
    Get an enhanced logger instance.
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        EnhancedLogger instance
    """
    global _enhanced_loggers
    
    if name not in _enhanced_loggers:
        _enhanced_loggers[name] = EnhancedLogger(name, level)
    
    return _enhanced_loggers[name]


@contextmanager
def operation_context(
    logger_name: str,
    operation: str,
    **context
):
    """
    Context manager for operation logging and performance monitoring.
    
    Args:
        logger_name: Name of the logger to use
        operation: Operation being performed
        **context: Additional context information
    """
    logger = get_enhanced_logger(logger_name)
    start_time = time.time()
    
    logger.debug(f"Starting operation: {operation}", operation=operation, **context)
    
    try:
        yield context
        duration = time.time() - start_time
        
        logger.debug(f"Completed operation: {operation}", operation=operation, duration=duration, **context)
        logger.log_performance(operation, duration, **context)
        
    except Exception as error:
        duration = time.time() - start_time
        
        logger.debug(f"Failed operation: {operation}", operation=operation, duration=duration, **context)
        logger.log_error_with_context(error, operation, duration=duration, **context)
        
        raise


# Convenience functions for backward compatibility
def setup_logger(name: str, level: Union[str, int] = logging.INFO) -> logging.LoggerAdapter:
    """
    Setup a logger (backward compatibility function).
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Contextual logger adapter instance
    """
    enhanced_logger = get_enhanced_logger(name, level)
    return ContextLoggerAdapter(enhanced_logger.logger, {})


# Export enhanced components
__all__ = [
    "EnhancedLogger",
    "ContextLoggerAdapter",
    "StructuredFormatter", 
    "PerformanceLogger",
    "get_enhanced_logger",
    "get_performance_logger",
    "performance_monitor",
    "operation_context",
    "setup_logger"  # Backward compatibility
]
