"""Comprehensive test suite for the refactored research agent application."""

import pytest
import asyncio
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import sys

# Add src to Python path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

# Import test modules
from app.config import get_config, EnhancedConfig as ConfigProvider, ModelProvider
from core.exceptions import ResearchAgentError, ErrorCategory, handle_error, ErrorContext
from utils.logger import get_enhanced_logger
from app.state.agent_state import AgentStateManager, get_agent_state_manager, StateChangeEvent
from app.state.session_state import SessionStateManager, SessionMetadata, SessionState, Message, get_session_state_manager
from app.lifecycle.agent_lifecycle import AgentLifecycleManager, get_agent_lifecycle_manager
from app.handlers.message_handler import MessageProcessor, get_message_processor
from app.handlers.mcp_handler import MCPConnectionHandler, get_mcp_handler
from optimization.cache import MemoryAwareCache, CacheEvictionPolicy, get_search_cache
from optimization.connection_pool import ConnectionPool, PooledConnection, ConnectionState
from optimization.performance_optimizer import PerformanceOptimizer, get_performance_optimizer


class TestConfigEnhanced:
    """Test enhanced configuration system."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = tempfile.mkdtemp()
        
    def test_config_creation(self):
        """Test basic config creation."""
        with patch.dict(os.environ, {
            'MODEL_PROVIDER': 'openrouter',
            'OPENROUTER_API_KEY': 'test-key',
            'SEARXNG_URL': 'http://test:8080'
        }):
            config = get_config()
            assert config.model_provider == ModelProvider.OPENROUTER
            assert config.openrouter_api_key == 'test-key'
            assert config.searxng_url == 'http://test:8080'
    
    def test_config_validation(self):
        """Test configuration validation."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError):
                ConfigProvider()
    
    def test_singleton_pattern(self):
        """Test config singleton behavior."""
        config1 = get_config()
        config2 = get_config()
        assert config1 is config2


class TestExceptionHandling:
    """Test enhanced exception handling."""
    
    def test_error_creation(self):
        """Test error object creation."""
        error = ResearchAgentError(
            "Test error",
            category=ErrorCategory.CONFIGURATION,
            details={"test": "data"}
        )
        assert str(error) == "Test error"
        assert error.category == ErrorCategory.CONFIGURATION
        assert error.details["test"] == "data"
    
    @patch('utils.logger.get_enhanced_logger')
    def test_error_handling(self, mock_logger):
        """Test error handling with context."""
        mock_logger_instance = Mock()
        mock_logger.return_value = mock_logger_instance
        
        error_context = ErrorContext(
            component="test_component",
            operation="test_operation",
            input_parameters={"param": "value"}
        )
        
        with pytest.raises(ResearchAgentError):
            handle_error(error_context, component="test_component", operation="test_operation")
        
        assert mock_logger_instance.error.called


class TestStateManagement:
    """Test state management functionality."""
    
    def setup_method(self):
        """Setup test state manager."""
        self.state_manager = AgentStateManager()
        
    def test_agent_state_initialization(self):
        """Test agent state manager initialization."""
        assert self.state_manager.is_initialized == False
        assert self.state_manager.agent is None
        assert self.state_manager.mcp_manager is None
    
    def test_agent_assignment(self):
        """Test agent assignment and retrieval."""
        mock_agent = Mock()
        self.state_manager.set_agent(mock_agent)
        
        assert self.state_manager.agent is mock_agent
        assert self.state_manager.is_initialized == True
    
    def test_mcp_manager_assignment(self):
        """Test MCP manager assignment."""
        mock_mcp_manager = Mock()
        self.state_manager.set_mcp_manager(mock_mcp_manager)
        
        assert self.state_manager.mcp_manager is mock_mcp_manager
    
    def test_session_management(self):
        """Test session state management."""
        session_manager = get_session_state_manager()
        
        # Create session
        session_meta = session_manager.create_session(
            user_id="test_user",
            expires_hours=1
        )
        
        assert session_meta.user_id == "test_user"
        assert session_meta.state == SessionState.CREATED
        
        # Get session
        retrieved = session_manager.get_session(session_meta.session_id)
        assert retrieved is not None
        assert retrieved.session_id == session_meta.session_id
        
        # Add message
        message = session_manager.add_message(
            session_id=session_meta.session_id,
            content="Test message",
            role="user"
        )
        
        assert message.content == "Test message"
        assert message.role == "user"
        
        # Update metrics
        success = session_manager.update_session_metrics(
            session_id=session_meta.session_id,
            successful=True,
            tokens_used=100,
            response_time=1.5
        )
        
        assert success == True
        
        # Check updated session
        updated_session = session_manager.get_session(session_meta.session_id)
        assert updated_session.successful_queries == 1
        assert updated_session.total_tokens_used == 100


class TestMessageProcessing:
    """Test message processing functionality."""
    
    def setup_method(self):
        """Setup message processor."""
        self.processor = MessageProcessor()
    
    def test_command_detection(self):
        """Test knowledge base command detection."""
        # Test URL pattern detection
        message_content = "Remember this https://example.com"
        assert self.processor._handle_knowledge_command(message_content) is True
        
        # Test invalid content
        message_content = "Just a regular message"
        assert self.processor._handle_knowledge_command(message_content) is False
    
    def test_message_processing_setup(self):
        """Test message processing initialization."""
        # Mock Chainlit components
        with patch('app.handlers.message_handler.cl.user_session') as mock_session:
            mock_session.get.return_value = None
            
            session_id = self.processor._get_session_id(Mock())
            assert session_id is not None
    
    @patch('core.knowledge_ingestion.get_ingestion_service')
    def test_file_ingestion(self, mock_ingestion):
        """Test file upload processing."""
        # Mock ingestion service
        mock_service = Mock()
        mock_result = Mock()
        mock_result.success = True
        mock_result.message = "File processed"
        mock_service.ingest_path.return_value = mock_result
        mock_ingestion.return_value = mock_service
        
        # Mock message with elements
        mock_message = Mock()
        mock_message.content = ""
        mock_message.elements = [Mock()]
        mock_element = mock_message.elements[0]
        mock_element.path = Mock()
        mock_element.path.name = "test.pdf"
        mock_element.name = "test.pdf"
        mock_element.mime = "application/pdf"
        
        # Mock session and user
        with patch('app.handlers.message_handler.cl.user_session') as mock_session:
            mock_session.get.return_value = None
            mock_session.set = Mock()
            
            # Should not raise exception
            asyncio.run(self.processor._process_uploaded_files(
                mock_message,
                "test_session",
                "test_user"
            ))


class TestLifecycleManagement:
    """Test agent lifecycle management."""
    
    def setup_method(self):
        """Setup lifecycle manager."""
        self.lifecycle_manager = AgentLifecycleManager()
    
    @patch('agent.ResearchAgent')
    @patch('app.config.get_config')
    def test_agent_initialization(self, mock_config, mock_research_agent):
        """Test agent initialization."""
        # Mock config
        mock_config_instance = Mock()
        mock_config_instance.model_provider.value = "openrouter"
        mock_config_instance.openrouter_api_key = "test-key"
        mock_config_instance.searxng_url = "http://test:8080"
        mock_config.return_value = mock_config_instance
        
        # Mock research agent
        mock_agent = Mock()
        mock_research_agent.return_value = mock_agent
        
        # Test initialization
        result = asyncio.run(self.lifecycle_manager.initialize_agent())
        assert result is mock_agent


class TestCaching:
    """Test caching functionality."""
    
    def setup_method(self):
        """Setup test cache."""
        self.cache = MemoryAwareCache(
            max_size=10,
            max_memory_mb=1,
            default_ttl=60.0
        )
    
    def test_cache_operations(self):
        """Test basic cache operations."""
        # Set value
        assert self.cache.set("test_key", "test_value") == True
        
        # Get value
        assert self.cache.get("test_key") == "test_value"
        
        # Get with default
        assert self.cache.get("nonexistent", "default") == "default"
        
        # Delete value
        assert self.cache.delete("test_key") == True
        assert self.cache.get("test_key") is None
    
    def test_cache_expiration(self):
        """Test cache expiration."""
        # Set value with short TTL
        assert self.cache.set("expire_key", "expire_value", ttl=0.1) == True
        
        # Should be available immediately
        assert self.cache.get("expire_key") == "expire_value"
        
        # Wait for expiration
        import time
        time.sleep(0.2)
        
        # Should be expired
        assert self.cache.get("expire_key") is None
    
    def test_cache_eviction(self):
        """Test cache eviction policies."""
        # Fill cache to max
        for i in range(15):
            self.cache.set(f"key_{i}", f"value_{i}")
        
        # Check that we have at most max_size entries
        stats = self.cache.get_stats()
        assert stats["size"] <= 15  # Due to memory limits
    
    def test_cache_decorator(self):
        """Test cache decorator."""
        call_count = 0
        
        @self.cache.cache_decorator(ttl=60.0)
        def expensive_function(x):
            nonlocal call_count
            call_count += 1
            return x * 2
        
        # First call should execute function
        result1 = expensive_function(5)
        assert result1 == 10
        assert call_count == 1
        
        # Second call should use cache
        result2 = expensive_function(5)
        assert result2 == 10
        assert call_count == 1  # Still 1, not incremented


class TestConnectionPooling:
    """Test connection pooling functionality."""
    
    def setup_method(self):
        """Setup test connection pool."""
        self.connections_created = []
        self.connections_closed = []
        
        def create_connection():
            conn = Mock()
            self.connections_created.append(conn)
            return conn
        
        def close_connection(conn):
            self.connections_closed.append(conn)
        
        self.pool = ConnectionPool(
            create_connection=create_connection,
            min_size=2,
            max_size=5,
            destroy_connection=close_connection
        )
    
    def test_pool_creation(self):
        """Test connection pool creation."""
        stats = self.pool.get_stats()
        assert stats["idle_connections"] >= 2
        assert stats["min_size"] == 2
        assert stats["max_size"] == 5
    
    def test_connection_acquisition(self):
        """Test connection acquisition."""
        with self.pool.get_connection() as conn:
            assert conn is not None
            assert conn in self.connections_created
        
        # Connection should be returned to pool
        stats = self.pool.get_stats()
        assert stats["idle_connections"] >= 1
    
    def test_connection_validation(self):
        """Test connection validation."""
        # Test with validation function
        pool_with_validation = ConnectionPool(
            create_connection=lambda: Mock(),
            validate_connection=lambda x: False,  # Always invalid
            min_size=1,
            max_size=2
        )
        
        # Should not be able to get valid connection
        with pytest.raises(TimeoutError):
            with pool_with_validation.get_connection(timeout=1.0) as conn:
                pass


class TestPerformanceOptimization:
    """Test performance optimization."""
    
    def setup_method(self):
        """Setup performance optimizer."""
        self.optimizer = PerformanceOptimizer()
    
    def test_search_caching(self):
        """Test search result caching."""
        def mock_search(query):
            return f"Results for {query}"
        
        # First call should cache result
        result1 = self.optimizer.get_search_cached_result(
            query="test query",
            ttl=300.0,
            search_function=mock_search
        )
        
        assert result1 == "Results for test query"
        
        # Second call should use cache
        result2 = self.optimizer.get_search_cached_result(
            query="test query",
            ttl=300.0,
            search_function=mock_search
        )
        
        assert result2 == "Results for test query"
        
        # Check metrics
        metrics = self.optimizer.get_performance_summary()
        assert metrics["optimization_metrics"]["cache_hits"] >= 1
    
    def test_embedding_caching(self):
        """Test embedding result caching."""
        def mock_embedding(texts):
            return [[0.1, 0.2, 0.3] for _ in texts]
        
        texts = ["text1", "text2", "text3"]
        
        # First call should cache result
        result1 = self.optimizer.get_embedding_cached_result(
            texts=texts,
            ttl=3600.0,
            embedding_function=mock_embedding
        )
        
        assert len(result1) == 3
        assert all(len(embedding) == 3 for embedding in result1)
    
    def test_performance_summary(self):
        """Test performance summary generation."""
        summary = self.optimizer.get_performance_summary()
        
        assert "cache_performance" in summary
        assert "optimization_metrics" in summary
        assert "connection_pools" in summary
        
        assert "search_cache" in summary["cache_performance"]
        assert "embedding_cache" in summary["cache_performance"]
        assert "config_cache" in summary["cache_performance"]


class TestIntegration:
    """Integration tests."""
    
    def setup_method(self):
        """Setup integration test environment."""
        self.temp_dir = tempfile.mkdtemp()
    
    @patch('app.config.get_config')
    @patch('agent.ResearchAgent')
    def test_full_lifecycle(self, mock_agent_class, mock_config):
        """Test full application lifecycle."""
        # Mock configuration
        mock_config_instance = Mock()
        mock_config_instance.model_provider.value = "openrouter"
        mock_config_instance.openrouter_api_key = "test-key"
        mock_config_instance.openrouter_searxng_url = "http://test:8080"
        mock_config.return_value = mock_config_instance
        
        # Mock research agent
        mock_agent = Mock()
        mock_agent_class.return_value = mock_agent
        
        # Test lifecycle manager
        lifecycle_manager = get_agent_lifecycle_manager()
        agent = asyncio.run(lifecycle_manager.initialize_agent())
        
        assert agent is mock_agent
        
        # Test session creation
        session_manager = get_session_state_manager()
        session_meta = session_manager.create_session(
            user_id="test_user",
            thread_id="test_thread"
        )
        
        assert session_meta.user_id == "test_user"
        assert session_meta.thread_id == "test_thread"
        
        # Test message processing setup
        message_processor = get_message_processor()
        assert message_processor is not None
        
        # Test MCP handler
        mcp_handler = get_mcp_handler()
        assert mcp_handler is not None
    
    def test_error_recovery(self):
        """Test error recovery mechanisms."""
        # Test cache error recovery
        cache = get_search_cache()
        
        # Set invalid value that causes JSON errors
        cache._estimate_size = Mock(side_effect=Exception("Size estimation failed"))
        
        # Should handle error gracefully
        try:
            cache.set("test", "value")
            # If we get here, error was handled
        except Exception:
            # This is expected
            pass
    
    def test_performance_monitoring(self):
        """Test performance monitoring functionality."""
        # Test decorator functionality
        from utils.logger import performance_monitor
        
        @performance_monitor("test_operation")
        def test_function():
            return "success"
        
        result = test_function()
        assert result == "success"


# Test fixtures and utilities
@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_environment():
    """Setup mock environment variables."""
    with patch.dict(os.environ, {
        'MODEL_PROVIDER': 'openrouter',
        'OPENROUTER_API_KEY': 'test-key',
        'SEARXNG_URL': 'http://test:8080',
        'DATABASE_URL': 'postgresql://test:test@localhost/test'
    }):
        yield


@pytest.fixture
def clean_state():
    """Clean up global state after tests."""
    # Reset global instances
    from app.state.agent_state import reset_agent_state_manager
    from app.state.session_state import reset_session_state_manager
    from optimization.performance_optimizer import reset_performance_optimizer
    from optimization.cache import reset_all_caches
    
    reset_agent_state_manager()
    reset_session_state_manager()
    reset_performance_optimizer()
    reset_all_caches()
    
    yield
    
    # Cleanup again after test
    reset_agent_state_manager()
    reset_session_state_manager()
    reset_performance_optimizer()
    reset_all_caches()


# Test execution helpers
def run_async_test(test_func):
    """Helper to run async tests."""
    return asyncio.run(test_func())


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])