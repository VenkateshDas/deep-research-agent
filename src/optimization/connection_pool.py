"""Connection pooling system for database and HTTP connections."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Dict, List, Optional, Callable, Union, Generic, TypeVar
from dataclasses import dataclass, field
from contextlib import contextmanager
from queue import Queue, Empty
import weakref
from enum import Enum
import logging

from core.exceptions import handle_error, ErrorContext
from utils.logger import get_enhanced_logger


T = TypeVar('T')


class ConnectionState(Enum):
    """Connection states."""
    IDLE = "idle"
    ACTIVE = "active"
    CLOSED = "closed"
    ERROR = "error"


@dataclass
class PooledConnection:
    """Represents a pooled connection."""
    connection: Any
    created_at: float
    last_used: float
    state: ConnectionState = ConnectionState.IDLE
    usage_count: int = 0
    health_check_interval: float = 300.0  # 5 minutes
    
    def mark_used(self) -> None:
        """Mark connection as used."""
        self.last_used = time.time()
        self.usage_count += 1
        self.state = ConnectionState.ACTIVE
    
    def mark_idle(self) -> None:
        """Mark connection as idle."""
        self.state = ConnectionState.IDLE
    
    def mark_error(self) -> None:
        """Mark connection as error."""
        self.state = ConnectionState.ERROR
    
    def is_healthy(self) -> bool:
        """Check if connection is healthy."""
        if self.state == ConnectionState.CLOSED:
            return False
        
        current_time = time.time()
        if current_time - self.last_used > self.health_check_interval:
            return False
        
        return True
    
    def get_age(self) -> float:
        """Get connection age in seconds."""
        return time.time() - self.created_at


class ConnectionPool(Generic[T]):
    """Generic connection pool for managing multiple connections."""
    
    def __init__(
        self,
        create_connection: Callable[[], T],
        min_size: int = 5,
        max_size: int = 20,
        max_idle_time: float = 300.0,  # 5 minutes
        health_check_interval: float = 60.0,  # 1 minute
        validate_connection: Optional[Callable[[T], bool]] = None,
        destroy_connection: Optional[Callable[[T], None]] = None
    ):
        """
        Initialize connection pool.
        
        Args:
            create_connection: Function to create new connections
            min_size: Minimum number of connections to maintain
            max_size: Maximum number of connections allowed
            max_idle_time: Maximum time a connection can be idle
            health_check_interval: Interval for health checks
            validate_connection: Function to validate connections
            destroy_connection: Function to destroy connections
        """
        self.create_connection = create_connection
        self.min_size = min_size
        self.max_size = max_size
        self.max_idle_time = max_idle_time
        self.health_check_interval = health_check_interval
        self.validate_connection = validate_connection or (lambda x: True)
        self.destroy_connection = destroy_connection or (lambda x: None)
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Connection storage
        self._idle_connections: Queue[PooledConnection] = Queue()
        self._active_connections: Dict[int, PooledConnection] = {}
        self._next_id = 0
        
        # Statistics
        self._total_created = 0
        self._total_destroyed = 0
        self._health_check_failures = 0
        
        # Logger
        self.logger = get_enhanced_logger("connection_pool")
        
        # Background health check thread
        self._health_check_thread = threading.Thread(target=self._health_check_loop, daemon=True)
        self._health_check_thread.start()
        
        # Initialize with minimum connections
        for _ in range(min_size):
            try:
                pooled_conn = self._create_new_connection()
                self._idle_connections.put(pooled_conn)
            except Exception as e:
                self.logger.error("Failed to initialize connection", error=str(e))
        
        self.logger.info(
            "Connection pool initialized",
            min_size=min_size,
            max_size=max_size,
            max_idle_time=max_idle_time
        )
    
    @contextmanager
    def get_connection(self, timeout: float = 30.0):
        """
        Get a connection from the pool.
        
        Args:
            timeout: Timeout for getting a connection
            
        Yields:
            Pooled connection
        """
        connection_id = None
        try:
            # Get connection from pool or create new one
            pooled_conn = self._acquire_connection(timeout)
            connection_id = id(pooled_conn.connection)
            
            # Mark as used
            with self._lock:
                self._active_connections[connection_id] = pooled_conn
                pooled_conn.mark_used()
            
            yield pooled_conn.connection
            
        except Exception as error:
            self.logger.error("Error using connection", connection_id=connection_id, error=str(error))
            raise
        finally:
            if connection_id is not None:
                self._release_connection(connection_id)
    
    def _acquire_connection(self, timeout: float) -> PooledConnection:
        """Acquire a connection from the pool."""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            with self._lock:
                # Try to get idle connection
                try:
                    pooled_conn = self._idle_connections.get_nowait()
                    
                    # Validate connection
                    if not self.validate_connection(pooled_conn.connection):
                        self.logger.warning("Invalid connection detected, destroying")
                        self._destroy_connection(pooled_conn.connection)
                        continue
                    
                    return pooled_conn
                    
                except Empty:
                    pass
                
                # Create new connection if under max size
                if len(self._active_connections) + self._idle_connections.qsize() < self.max_size:
                    pooled_conn = self._create_new_connection()
                    # Validate newly created connection too
                    if not self.validate_connection(pooled_conn.connection):
                        self.logger.warning("Newly created connection invalid, destroying")
                        self._destroy_connection(pooled_conn.connection)
                        continue
                    return pooled_conn
            
            # Wait a bit before retrying
            time.sleep(0.1)
        
        raise TimeoutError(f"Failed to acquire connection within {timeout} seconds")
    
    def _release_connection(self, connection_id: int) -> None:
        """Release a connection back to the pool."""
        with self._lock:
            pooled_conn = self._active_connections.pop(connection_id, None)
            if pooled_conn is None:
                return
            
            # Check if connection should be destroyed
            current_time = time.time()
            if (current_time - pooled_conn.created_at > self.max_idle_time or
                not pooled_conn.is_healthy()):
                self._destroy_connection(pooled_conn.connection)
                return
            
            # Return to idle pool
            pooled_conn.mark_idle()
            self._idle_connections.put(pooled_conn)
    
    def _create_new_connection(self) -> PooledConnection:
        """Create a new connection."""
        try:
            connection = self.create_connection()
            pooled_conn = PooledConnection(
                connection=connection,
                created_at=time.time(),
                last_used=time.time()
            )
            
            self._total_created += 1
            self._next_id += 1
            
            self.logger.debug("Created new connection", connection_id=self._next_id)
            return pooled_conn
            
        except Exception as error:
            self.logger.error("Failed to create new connection", error=str(error))
            raise
    
    def _destroy_connection(self, connection: T) -> None:
        """Destroy a connection."""
        try:
            self.destroy_connection(connection)
            self._total_destroyed += 1
            self.logger.debug("Destroyed connection")
        except Exception as error:
            self.logger.error("Error destroying connection", error=str(error))
    
    def _health_check_loop(self) -> None:
        """Background health check loop."""
        while True:
            try:
                time.sleep(self.health_check_interval)
                self._perform_health_check()
            except Exception as error:
                self.logger.error("Error in health check loop", error=str(error))
    
    def _perform_health_check(self) -> None:
        """Perform health check on all connections."""
        with self._lock:
            current_time = time.time()
            idle_connections = []
            
            # Check idle connections
            while not self._idle_connections.empty():
                try:
                    connection = self._idle_connections.get_nowait()
                    idle_connections.append(connection)
                except Empty:
                    break
            
            # Validate and return healthy connections
            healthy_connections = []
            for pooled_conn in idle_connections:
                if self.validate_connection(pooled_conn.connection):
                    healthy_connections.append(pooled_conn)
                else:
                    self._destroy_connection(pooled_conn.connection)
                    self._health_check_failures += 1
            
            # Return healthy connections to pool
            for pooled_conn in healthy_connections:
                self._idle_connections.put(pooled_conn)
            
            if self._health_check_failures > 0:
                self.logger.warning(
                    "Health check completed",
                    healthy=len(healthy_connections),
                    unhealthy=self._health_check_failures
                )
                self._health_check_failures = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics."""
        with self._lock:
            return {
                "idle_connections": self._idle_connections.qsize(),
                "active_connections": len(self._active_connections),
                "total_connections": (
                    self._idle_connections.qsize() + len(self._active_connections)
                ),
                "min_size": self.min_size,
                "max_size": self.max_size,
                "total_created": self._total_created,
                "total_destroyed": self._total_destroyed,
                "health_check_failures": self._health_check_failures
            }
    
    def close_all(self) -> None:
        """Close all connections in the pool."""
        with self._lock:
            # Close idle connections
            while not self._idle_connections.empty():
                try:
                    pooled_conn = self._idle_connections.get_nowait()
                    self._destroy_connection(pooled_conn.connection)
                except Empty:
                    break
            
            # Close active connections
            for connection in self._active_connections.values():
                self._destroy_connection(connection.connection)
            
            self._active_connections.clear()
            
            self.logger.info("All connections closed", total_destroyed=self._total_destroyed)


# HTTP Connection Pool for requests
class HTTPConnectionPool(ConnectionPool):
    """Specialized connection pool for HTTP connections."""
    
    def __init__(
        self,
        session_factory: Callable,
        **kwargs
    ):
        """
        Initialize HTTP connection pool.
        
        Args:
            session_factory: Function to create HTTP sessions
            **kwargs: Additional arguments for ConnectionPool
        """
        def create_session():
            return session_factory()
        
        def close_session(session):
            if hasattr(session, 'close'):
                session.close()
        
        super().__init__(
            create_connection=create_session,
            validate_connection=self._validate_session,
            destroy_connection=close_session,
            **kwargs
        )
    
    def _validate_session(self, session) -> bool:
        """Validate HTTP session."""
        try:
            # Basic validation - check if session exists and has basic attributes
            return hasattr(session, 'get') or hasattr(session, 'request')
        except Exception:
            return False


# Database Connection Pool
class DatabaseConnectionPool(ConnectionPool):
    """Specialized connection pool for database connections."""
    
    def __init__(
        self,
        connection_string: str,
        driver_module: str,
        **kwargs
    ):
        """
        Initialize database connection pool.
        
        Args:
            connection_string: Database connection string
            driver_module: Database driver module name
            **kwargs: Additional arguments for ConnectionPool
        """
        def create_connection():
            if driver_module == "psycopg":
                import psycopg
                return psycopg.connect(connection_string)
            elif driver_module == "asyncpg":
                import asyncpg
                return asyncpg.connect(connection_string)
            elif driver_module == "sqlite":
                import sqlite3
                return sqlite3.connect(connection_string)
            else:
                raise ValueError(f"Unsupported driver module: {driver_module}")
        
        def close_connection(conn):
            if hasattr(conn, 'close'):
                conn.close()
        
        def validate_connection(conn):
            try:
                if driver_module in ("psycopg", "asyncpg"):
                    # Test PostgreSQL connection
                    cursor = conn.cursor()
                    cursor.execute("SELECT 1")
                    cursor.fetchone()
                    cursor.close()
                    return True
                elif driver_module == "sqlite":
                    # Test SQLite connection
                    conn.execute("SELECT 1")
                    return True
            except Exception:
                return False
            return True
        
        super().__init__(
            create_connection=create_connection,
            destroy_connection=close_connection,
            validate_connection=validate_connection,
            **kwargs
        )


# Global pool instances
_http_pools: Dict[str, HTTPConnectionPool] = {}
_db_pools: Dict[str, DatabaseConnectionPool] = {}


def get_http_pool(
    name: str,
    session_factory: Callable,
    **kwargs
) -> HTTPConnectionPool:
    """Get HTTP connection pool."""
    if name not in _http_pools:
        _http_pools[name] = HTTPConnectionPool(session_factory, **kwargs)
    return _http_pools[name]


def get_database_pool(
    name: str,
    connection_string: str,
    driver_module: str,
    **kwargs
) -> DatabaseConnectionPool:
    """Get database connection pool."""
    if name not in _db_pools:
        _db_pools[name] = DatabaseConnectionPool(connection_string, driver_module, **kwargs)
    return _db_pools[name]


def close_all_pools() -> None:
    """Close all connection pools."""
    for pool in _http_pools.values():
        pool.close_all()
    
    for pool in _db_pools.values():
        pool.close_all()
    
    _http_pools.clear()
    _db_pools.clear()


# Export components
__all__ = [
    "ConnectionPool",
    "HTTPConnectionPool",
    "DatabaseConnectionPool",
    "PooledConnection",
    "ConnectionState",
    "get_http_pool",
    "get_database_pool",
    "close_all_pools"
]