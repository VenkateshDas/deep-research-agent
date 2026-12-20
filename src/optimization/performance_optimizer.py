"""Performance optimization integration module."""

from __future__ import annotations

import time
import asyncio
from typing import Any, Dict, Optional, Callable, Union
from functools import wraps

from optimization.cache import get_search_cache, get_embedding_cache, get_configuration_cache
from optimization.connection_pool import get_http_pool, get_database_pool
from utils.logger import get_enhanced_logger, performance_monitor
from core.exceptions import handle_error, ErrorContext


class PerformanceOptimizer:
    """Central performance optimization manager."""
    
    def __init__(self):
        self.logger = get_enhanced_logger("performance_optimizer")
        
        # Initialize caches
        self.search_cache = get_search_cache()
        self.embedding_cache = get_embedding_cache()
        self.config_cache = get_configuration_cache()
        
        # Performance metrics
        self.metrics = {
            "cache_hits": 0,
            "cache_misses": 0,
            "search_optimizations": 0,
            "embedding_optimizations": 0,
            "connection_pool_optimizations": 0
        }
        
        self.logger.info("Performance optimizer initialized")
    
    def get_search_cached_result(
        self,
        query: str,
        ttl: float = 300.0,
        search_function: Optional[Callable] = None
    ) -> Any:
        """Get search result with caching."""
        cache_key = f"search:{query}"
        
        # Try cache first
        cached_result = self.search_cache.get(cache_key)
        if cached_result is not None:
            self.metrics["cache_hits"] += 1
            self.logger.debug("Search result retrieved from cache", query=query)
            return cached_result
        
        # Cache miss
        self.metrics["cache_misses"] += 1
        
        # Execute search if function provided
        if search_function:
            start_time = time.time()
            try:
                result = search_function(query)
                search_duration = time.time() - start_time
                
                # Cache the result
                self.search_cache.set(cache_key, result, ttl=ttl)
                self.metrics["search_optimizations"] += 1
                
                self.logger.debug(
                    "Search result cached",
                    query=query,
                    duration=search_duration,
                    cache_key=cache_key
                )
                
                return result
                
            except Exception as error:
                self.logger.error("Search execution failed", query=query, error=str(error))
                raise
        
        return None
    
    def get_embedding_cached_result(
        self,
        texts: list[str],
        ttl: float = 3600.0,
        embedding_function: Optional[Callable] = None
    ) -> Any:
        """Get embedding result with caching."""
        # Create cache key from text list
        cache_key = f"embedding:{hash(','.join(sorted(texts)))}"
        
        # Try cache first
        cached_result = self.embedding_cache.get(cache_key)
        if cached_result is not None:
            self.metrics["cache_hits"] += 1
            self.logger.debug("Embedding result retrieved from cache", texts_count=len(texts))
            return cached_result
        
        # Cache miss
        self.metrics["cache_misses"] += 1
        
        # Execute embedding if function provided
        if embedding_function:
            start_time = time.time()
            try:
                result = embedding_function(texts)
                embedding_duration = time.time() - start_time
                
                # Cache the result
                self.embedding_cache.set(cache_key, result, ttl=ttl)
                self.metrics["embedding_optimizations"] += 1
                
                self.logger.debug(
                    "Embedding result cached",
                    texts_count=len(texts),
                    duration=embedding_duration,
                    cache_key=cache_key
                )
                
                return result
                
            except Exception as error:
                self.logger.error("Embedding execution failed", texts_count=len(texts), error=str(error))
                raise
        
        return None
    
    def optimize_search_with_caching(
        self,
        search_function: Callable,
        query: str,
        **kwargs
    ) -> Any:
        """Execute search with automatic caching optimization."""
        @performance_monitor("search_optimized")
        def _optimized_search():
            return self.get_search_cached_result(
                query=query,
                ttl=kwargs.get("ttl", 300.0),
                search_function=lambda q: search_function(q, **kwargs)
            )
        
        return _optimized_search()
    
    def optimize_embedding_with_caching(
        self,
        embedding_function: Callable,
        texts: list[str],
        **kwargs
    ) -> Any:
        """Execute embedding with automatic caching optimization."""
        @performance_monitor("embedding_optimized")
        def _optimized_embedding():
            return self.get_embedding_cached_result(
                texts=texts,
                ttl=kwargs.get("ttl", 3600.0),
                embedding_function=lambda t: embedding_function(t, **kwargs)
            )
        
        return _optimized_embedding()
    
    def get_http_client(
        self,
        pool_name: str,
        session_factory: Callable,
        **pool_kwargs
    ):
        """Get optimized HTTP client with connection pooling."""
        pool = get_http_pool(pool_name, session_factory, **pool_kwargs)
        
        @performance_monitor("http_client_optimized")
        def _get_optimized_client():
            return pool.get_connection()
        
        return _get_optimized_client()
    
    def get_database_connection(
        self,
        pool_name: str,
        connection_string: str,
        driver_module: str,
        **pool_kwargs
    ):
        """Get optimized database connection with pooling."""
        pool = get_database_pool(pool_name, connection_string, driver_module, **pool_kwargs)
        
        @performance_monitor("database_connection_optimized")
        def _get_optimized_connection():
            return pool.get_connection()
        
        return _get_optimized_connection()
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        return {
            "cache_performance": {
                "search_cache": self.search_cache.get_stats(),
                "embedding_cache": self.embedding_cache.get_stats(),
                "config_cache": self.config_cache.get_stats()
            },
            "optimization_metrics": self.metrics.copy(),
            "connection_pools": {
                "http_pools": "see optimization.connection_pool module",
                "db_pools": "see optimization.connection_pool module"
            }
        }
    
    def reset_performance_metrics(self) -> None:
        """Reset all performance metrics."""
        self.metrics = {
            "cache_hits": 0,
            "cache_misses": 0,
            "search_optimizations": 0,
            "embedding_optimizations": 0,
            "connection_pool_optimizations": 0
        }
        self.logger.info("Performance metrics reset")


# Decorators for automatic performance optimization
def cache_search_results(ttl: float = 300.0):
    """Decorator to cache search function results."""
    def decorator(func):
        @wraps(func)
        def wrapper(query, *args, **kwargs):
            optimizer = get_performance_optimizer()
            return optimizer.get_search_cached_result(
                query=query,
                ttl=ttl,
                search_function=lambda q: func(q, *args, **kwargs)
            )
        return wrapper
    return decorator


def cache_embedding_results(ttl: float = 3600.0):
    """Decorator to cache embedding function results."""
    def decorator(func):
        @wraps(func)
        def wrapper(texts, *args, **kwargs):
            optimizer = get_performance_optimizer()
            return optimizer.get_embedding_cached_result(
                texts=texts,
                ttl=ttl,
                embedding_function=lambda t: func(t, *args, **kwargs)
            )
        return wrapper
    return decorator


def optimize_with_pool(
    pool_type: str = "http",
    pool_name: str = "default",
    **pool_config
):
    """
    Decorator to add connection pooling to functions.
    
    Args:
        pool_type: Type of pool ('http' or 'database')
        pool_name: Name of the pool
        **pool_config: Pool configuration parameters
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            optimizer = get_performance_optimizer()
            
            if pool_type == "http":
                pool = get_http_pool(
                    pool_name,
                    **pool_config
                )
                context = pool.get_connection
            elif pool_type == "database":
                pool = get_database_pool(
                    pool_name,
                    **pool_config
                )
                context = pool.get_connection
            else:
                raise ValueError(f"Unsupported pool type: {pool_type}")
            
            # Execute function with connection
            with context() as connection:
                return func(connection, *args, **kwargs)
        
        return wrapper
    return decorator


# Global performance optimizer instance
_performance_optimizer: Optional[PerformanceOptimizer] = None


def get_performance_optimizer() -> PerformanceOptimizer:
    """Get the global performance optimizer instance."""
    global _performance_optimizer
    if _performance_optimizer is None:
        _performance_optimizer = PerformanceOptimizer()
    return _performance_optimizer


def reset_performance_optimizer() -> None:
    """Reset the global performance optimizer instance."""
    global _performance_optimizer
    _performance_optimizer = None


# Export components
__all__ = [
    "PerformanceOptimizer",
    "cache_search_results",
    "cache_embedding_results",
    "optimize_with_pool",
    "get_performance_optimizer",
    "reset_performance_optimizer"
]