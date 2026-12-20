"""High-performance caching system with TTL, eviction policies, and memory management."""

from __future__ import annotations

import time
import threading
import weakref
from enum import Enum
from typing import Any, Dict, Optional, Callable, Union, Hashable
from dataclasses import dataclass, field
from collections import OrderedDict
from pathlib import Path
import json
import hashlib
import sys
from functools import wraps

from core.exceptions import handle_error, ErrorContext
from utils.logger import get_enhanced_logger


@dataclass
class CacheEntry:
    """Represents a single cache entry."""
    key: str
    value: Any
    created_at: float
    expires_at: Optional[float] = None
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)
    size_bytes: int = 0
    
    def is_expired(self, current_time: Optional[float] = None) -> bool:
        """Check if cache entry has expired."""
        if current_time is None:
            current_time = time.time()
        return self.expires_at is not None and current_time > self.expires_at
    
    def access(self) -> None:
        """Update access statistics."""
        self.access_count += 1
        self.last_accessed = time.time()


class CacheEvictionPolicy(Enum):
    """Cache eviction policies."""
    LRU = "lru"  # Least Recently Used
    LFU = "lfu"  # Least Frequently Used
    TTL = "ttl"  # Time To Live
    FIFO = "fifo"  # First In, First Out


class CacheMissError(Exception):
    """Raised when cache miss occurs."""
    pass


class MemoryAwareCache:
    """High-performance cache with memory management and eviction policies."""
    
    def __init__(
        self,
        max_size: int = 1000,
        max_memory_mb: int = 100,
        default_ttl: Optional[float] = None,
        eviction_policy: CacheEvictionPolicy = CacheEvictionPolicy.LRU,
        enable_persistence: bool = False,
        persist_path: Optional[str] = None,
        auto_cleanup_interval: float = 60.0
    ):
        """
        Initialize the memory-aware cache.
        
        Args:
            max_size: Maximum number of entries
            max_memory_mb: Maximum memory usage in MB
            default_ttl: Default TTL for entries in seconds
            eviction_policy: Eviction policy to use
            enable_persistence: Whether to persist cache to disk
            persist_path: Path for cache persistence
            auto_cleanup_interval: Automatic cleanup interval in seconds
        """
        self.max_size = max_size
        self.max_memory_bytes = max_memory_mb * 1024 * 1024
        self.default_ttl = default_ttl
        self.eviction_policy = eviction_policy
        self.enable_persistence = enable_persistence
        self.persist_path = Path(persist_path) if persist_path else Path("cache")
        self.auto_cleanup_interval = auto_cleanup_interval
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Cache storage
        self._cache: Dict[str, CacheEntry] = {}
        self._access_order = OrderedDict()  # For LRU tracking
        self._access_freq = {}  # For LFU tracking
        
        # Statistics
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        
        # Logger
        self.logger = get_enhanced_logger("cache")
        
        # Setup persistence
        if self.enable_persistence:
            self.persist_path.mkdir(exist_ok=True)
        
        # Start cleanup thread
        self._cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()
        
        self.logger.info(
            "Cache initialized",
            max_size=max_size,
            max_memory_mb=max_memory_mb,
            eviction_policy=eviction_policy.value
        )
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from cache."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return default
            
            if entry.is_expired():
                self._remove_entry(key)
                self._misses += 1
                return default
            
            # Update access statistics
            entry.access()
            self._access_order[key] = entry
            self._access_freq[key] = self._access_freq.get(key, 0) + 1
            
            self._hits += 1
            return entry.value
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[float] = None,
        force: bool = False
    ) -> bool:
        """Set value in cache."""
        with self._lock:
            current_time = time.time()
            expires_at = None
            
            # Calculate expiry time
            ttl_to_use = ttl or self.default_ttl
            if ttl_to_use is not None:
                expires_at = current_time + ttl_to_use
            
            # Estimate size
            size_bytes = self._estimate_size(value)
            
            # Check if we need to evict
            if not force and not self._can_fit(key, size_bytes):
                if not self._evict_entries():
                    self.logger.warning("Failed to evict entries to make space")
                    return False
            
            # Create entry
            entry = CacheEntry(
                key=key,
                value=value,
                created_at=current_time,
                expires_at=expires_at,
                size_bytes=size_bytes
            )
            
            # Update cache
            self._cache[key] = entry
            self._access_order[key] = entry
            self._access_freq[key] = self._access_freq.get(key, 0)
            
            self.logger.debug("Cache entry set", key=key, size_bytes=size_bytes, ttl=ttl_to_use)
            return True
    
    def delete(self, key: str) -> bool:
        """Delete entry from cache."""
        with self._lock:
            if key in self._cache:
                self._remove_entry(key)
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
            self._access_freq.clear()
            
            self.logger.info("Cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            current_time = time.time()
            total_memory = sum(entry.size_bytes for entry in self._cache.values())
            
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "memory_used_mb": total_memory / (1024 * 1024),
                "memory_limit_mb": self.max_memory_bytes / (1024 * 1024),
                "hit_rate": self._hits / max(1, self._hits + self._misses),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "entries": [
                    {
                        "key": entry.key,
                        "age_seconds": current_time - entry.created_at,
                        "expires_in": entry.expires_at - current_time if entry.expires_at else None,
                        "access_count": entry.access_count,
                        "size_bytes": entry.size_bytes
                    }
                    for entry in self._cache.values()
                ]
            }
    
    def _can_fit(self, key: str, size_bytes: int) -> bool:
        """Check if entry can fit in cache."""
        # Check size limit
        current_size = len(self._cache)
        if current_size >= self.max_size:
            return False
        
        # Check memory limit
        current_memory = sum(entry.size_bytes for entry in self._cache.values())
        if current_memory + size_bytes > self.max_memory_bytes:
            return False
        
        return True
    
    def _evict_entries(self) -> bool:
        """Evict entries according to policy."""
        if not self._cache:
            return True
        
        try:
            if self.eviction_policy == CacheEvictionPolicy.LRU:
                return self._evict_lru()
            elif self.eviction_policy == CacheEvictionPolicy.LFU:
                return self._evict_lfu()
            elif self.eviction_policy == CacheEvictionPolicy.TTL:
                return self._evict_expired()
            elif self.eviction_policy == CacheEvictionPolicy.FIFO:
                return self._evict_fifo()
            else:
                return self._evict_lru()
                
        except Exception as error:
            self.logger.error("Error during eviction", error=str(error))
            return False
    
    def _evict_lru(self) -> bool:
        """Evict least recently used entry."""
        if not self._access_order:
            return False
        
        # Remove least recently used
        key, _ = self._access_order.popitem(last=False)
        self._remove_entry(key)
        self._evictions += 1
        
        return True
    
    def _evict_lfu(self) -> bool:
        """Evict least frequently used entry."""
        if not self._access_freq:
            return False
        
        # Find least frequently used
        lfu_key = min(self._access_freq, key=self._access_freq.get)
        self._remove_entry(lfu_key)
        self._access_freq.pop(lfu_key, None)
        self._evictions += 1
        
        return True
    
    def _evict_expired(self) -> bool:
        """Evict expired entries."""
        current_time = time.time()
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry.is_expired(current_time)
        ]
        
        if not expired_keys:
            # If no expired entries, evict LRU
            return self._evict_lru()
        
        # Remove expired entries
        for key in expired_keys:
            self._remove_entry(key)
        
        self._evictions += len(expired_keys)
        return True
    
    def _evict_fifo(self) -> bool:
        """Evict first in, first out."""
        if not self._cache:
            return False
        
        # Find oldest entry
        oldest_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].created_at
        )
        
        self._remove_entry(oldest_key)
        self._evictions += 1
        
        return True
    
    def _remove_entry(self, key: str) -> None:
        """Remove entry from cache."""
        if key in self._cache:
            del self._cache[key]
        if key in self._access_order:
            del self._access_order[key]
        if key in self._access_freq:
            del self._access_freq[key]
    
    def _estimate_size(self, value: Any) -> int:
        """Estimate size of value in bytes."""
        try:
            # Use JSON serialization for size estimation
            json_str = json.dumps(value, default=str)
            return len(json_str.encode('utf-8'))
        except Exception:
            # Fallback to string representation
            return len(str(value).encode('utf-8'))
    
    def _cleanup_loop(self) -> None:
        """Background cleanup loop."""
        while True:
            try:
                time.sleep(self.auto_cleanup_interval)
                self._cleanup_expired()
            except Exception as error:
                self.logger.error("Error in cache cleanup loop", error=str(error))
    
    def _cleanup_expired(self) -> None:
        """Remove expired entries."""
        with self._lock:
            current_time = time.time()
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired(current_time)
            ]
            
            for key in expired_keys:
                self._remove_entry(key)
            
            if expired_keys:
                self.logger.debug("Cleaned up expired entries", count=len(expired_keys))
    
    def cache_decorator(
        self,
        ttl: Optional[float] = None,
        key_func: Optional[Callable] = None,
        cache_errors: bool = False
    ):
        """
        Decorator for automatic caching of function results.
        
        Args:
            ttl: Time to live for cached results
            key_func: Function to generate cache key
            cache_errors: Whether to cache error results
        """
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Generate cache key
                if key_func:
                    cache_key = key_func(*args, **kwargs)
                else:
                    # Generate key from function name and arguments
                    key_data = f"{func.__name__}:{str(args)}:{str(sorted(kwargs.items()))}"
                    cache_key = hashlib.md5(key_data.encode()).hexdigest()
                
                # Try to get from cache
                try:
                    result = self.get(cache_key)
                    if result is not None:
                        return result
                except Exception as error:
                    self.logger.debug("Cache get failed", error=str(error))
                
                # Execute function
                try:
                    result = func(*args, **kwargs)
                    
                    # Cache successful result
                    try:
                        self.set(cache_key, result, ttl=ttl)
                    except Exception as error:
                        self.logger.debug("Cache set failed", error=str(error))
                    
                    return result
                    
                except Exception as error:
                    if cache_errors:
                        try:
                            self.set(cache_key, f"ERROR: {str(error)}", ttl=ttl)
                        except Exception as cache_error:
                            self.logger.debug("Cache set error failed", error=str(cache_error))
                    raise
            
            return wrapper
        return decorator


# Global cache instances
_search_cache: Optional[MemoryAwareCache] = None
_embedding_cache: Optional[MemoryAwareCache] = None
_configuration_cache: Optional[MemoryAwareCache] = None


def get_search_cache() -> MemoryAwareCache:
    """Get the global search cache instance."""
    global _search_cache
    if _search_cache is None:
        _search_cache = MemoryAwareCache(
            max_size=1000,
            max_memory_mb=50,
            default_ttl=300.0,  # 5 minutes
            eviction_policy=CacheEvictionPolicy.LRU,
            enable_persistence=True,
            persist_path="cache/search"
        )
    return _search_cache


def get_embedding_cache() -> MemoryAwareCache:
    """Get the global embedding cache instance."""
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = MemoryAwareCache(
            max_size=500,
            max_memory_mb=100,
            default_ttl=3600.0,  # 1 hour
            eviction_policy=CacheEvictionPolicy.LFU,
            enable_persistence=True,
            persist_path="cache/embeddings"
        )
    return _embedding_cache


def get_configuration_cache() -> MemoryAwareCache:
    """Get the global configuration cache instance."""
    global _configuration_cache
    if _configuration_cache is None:
        _configuration_cache = MemoryAwareCache(
            max_size=100,
            max_memory_mb=10,
            default_ttl=1800.0,  # 30 minutes
            eviction_policy=CacheEvictionPolicy.TTL,
            enable_persistence=False
        )
    return _configuration_cache


def reset_all_caches() -> None:
    """Reset all global cache instances."""
    global _search_cache, _embedding_cache, _configuration_cache
    _search_cache = None
    _embedding_cache = None
    _configuration_cache = None


# Export components
__all__ = [
    "MemoryAwareCache",
    "CacheEvictionPolicy",
    "CacheMissError",
    "get_search_cache",
    "get_embedding_cache", 
    "get_configuration_cache",
    "reset_all_caches"
]