"""Intelligent chunking strategy selection based on document type and content."""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path
from typing import Optional

from agno.knowledge.chunking.agentic import AgenticChunking
from agno.knowledge.chunking.document import DocumentChunking
from agno.knowledge.chunking.fixed import FixedSizeChunking
from agno.knowledge.chunking.recursive import RecursiveChunking
from agno.knowledge.chunking.semantic import SemanticChunking
from agno.knowledge.chunking.strategy import ChunkingStrategy

from app.config import ChunkStrategy, config
from utils.logger import setup_logger

logger = setup_logger("chunking_strategy_selector")


class ChunkingStrategySelector:
    """
    Intelligently selects the best chunking strategy based on document characteristics.
    
    Implements the strategy selection logic from the RAG improvement plan:
    - AUTO: Automatically detect best strategy based on document type
    - RECURSIVE: Best for long documents (PDFs, articles)
    - SEMANTIC: Best for conceptually dense content
    - AGENTIC: Best for complex, multi-topic documents
    - FIXED: Fast processing for simple content
    - HYBRID: Combines multiple strategies
    """
    
    # Document type patterns for strategy selection
    PDF_EXTENSIONS = {".pdf"}
    MARKDOWN_EXTENSIONS = {".md", ".markdown"}
    CODE_EXTENSIONS = {".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".rb"}
    STRUCTURED_EXTENSIONS = {".json", ".yaml", ".yml", ".xml", ".toml"}
    
    def __init__(self, embedder: Optional[any] = None):
        """
        Initialize the strategy selector.
        
        Args:
            embedder: Optional embedder for semantic chunking
        """
        self.embedder = embedder
        self.chunk_size = config.knowledge_chunk_size
        self.chunk_overlap = config.knowledge_chunk_overlap
        self.semantic_threshold = config.knowledge_semantic_threshold
        
    def select_strategy(
        self,
        strategy_type: ChunkStrategy,
        file_path: Optional[Path] = None,
        mime_type: Optional[str] = None,
        content_preview: Optional[str] = None,
    ) -> ChunkingStrategy:
        """
        Select the appropriate chunking strategy.
        
        Args:
            strategy_type: The configured strategy type
            file_path: Optional file path for type detection
            mime_type: Optional MIME type
            content_preview: Optional content preview for analysis
            
        Returns:
            ChunkingStrategy instance
        """
        if strategy_type == ChunkStrategy.AUTO:
            return self._auto_select_strategy(file_path, mime_type, content_preview)
        elif strategy_type == ChunkStrategy.RECURSIVE:
            return self._create_recursive_strategy()
        elif strategy_type == ChunkStrategy.SEMANTIC:
            return self._create_semantic_strategy()
        elif strategy_type == ChunkStrategy.AGENTIC:
            return self._create_agentic_strategy()
        elif strategy_type == ChunkStrategy.FIXED:
            return self._create_fixed_strategy()
        elif strategy_type == ChunkStrategy.HYBRID:
            return self._create_hybrid_strategy(file_path, mime_type)
        else:  # DOCUMENT (fallback)
            return self._create_document_strategy()
    
    def _auto_select_strategy(
        self,
        file_path: Optional[Path],
        mime_type: Optional[str],
        content_preview: Optional[str],
    ) -> ChunkingStrategy:
        """
        Automatically select the best strategy based on document characteristics.
        
        Selection logic:
        - PDFs/Long documents → Recursive
        - Code files → Recursive (respects structure)
        - Markdown → Recursive (respects headers)
        - Structured data → Document
        - Dense content → Semantic (if embedder available)
        - Default → Recursive
        """
        # Determine file extension
        extension = ""
        if file_path:
            extension = file_path.suffix.lower()
        elif mime_type:
            extension = mimetypes.guess_extension(mime_type) or ""
        
        logger.debug(f"Auto-selecting strategy for extension: {extension}, mime: {mime_type}")
        
        # PDF documents - use recursive for better structure preservation
        if extension in self.PDF_EXTENSIONS or (mime_type and "pdf" in mime_type):
            logger.info("Selected RECURSIVE strategy for PDF document")
            return self._create_recursive_strategy()
        
        # Code files - use recursive to respect code structure
        if extension in self.CODE_EXTENSIONS:
            logger.info("Selected RECURSIVE strategy for code file")
            return self._create_recursive_strategy()
        
        # Markdown - use recursive to respect headers
        if extension in self.MARKDOWN_EXTENSIONS:
            logger.info("Selected RECURSIVE strategy for Markdown")
            return self._create_recursive_strategy()
        
        # Structured data - use document chunking
        if extension in self.STRUCTURED_EXTENSIONS:
            logger.info("Selected DOCUMENT strategy for structured data")
            return self._create_document_strategy()
        
        # For dense content with embedder available, use semantic
        if self.embedder and content_preview:
            # Simple heuristic: if content has many technical terms or is dense
            if self._is_dense_content(content_preview):
                logger.info("Selected SEMANTIC strategy for dense content")
                return self._create_semantic_strategy()
        
        # Default to recursive - best general-purpose strategy
        logger.info("Selected RECURSIVE strategy (default)")
        return self._create_recursive_strategy()
    
    def _is_dense_content(self, content: str) -> bool:
        """
        Heuristic to determine if content is conceptually dense.
        
        Args:
            content: Content preview
            
        Returns:
            True if content appears dense
        """
        if not content or len(content) < 100:
            return False
        
        # Check for technical indicators
        technical_indicators = [
            "algorithm", "implementation", "architecture", "framework",
            "methodology", "analysis", "research", "study", "theory",
            "model", "system", "approach", "technique", "method"
        ]
        
        content_lower = content.lower()
        indicator_count = sum(1 for indicator in technical_indicators if indicator in content_lower)
        
        # If multiple technical terms in preview, consider it dense
        return indicator_count >= 3
    
    def _create_recursive_strategy(self) -> RecursiveChunking:
        """
        Create recursive chunking strategy.
        
        Best for: Long documents, PDFs, articles, code
        - Respects document structure
        - Uses built-in separators (\n, .)
        - Good balance of quality and speed
        """
        return RecursiveChunking(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
    
    def _create_semantic_strategy(self) -> ChunkingStrategy:
        """
        Create semantic chunking strategy.
        
        Best for: Conceptually dense content
        - Uses embeddings to find natural breakpoints
        - Higher quality but slower
        - Requires embedder
        """
        if not self.embedder:
            logger.warning("Semantic chunking requested but no embedder available, falling back to recursive")
            return self._create_recursive_strategy()
        
        try:
            return SemanticChunking(
                embedder=self.embedder,
                chunk_size=self.chunk_size,
                similarity_threshold=self.semantic_threshold,
            )
        except Exception as e:
            logger.warning(f"Failed to create semantic chunking strategy: {e}, falling back to recursive")
            return self._create_recursive_strategy()
    
    def _create_agentic_strategy(self) -> AgenticChunking:
        """
        Create agentic chunking strategy.
        
        Best for: Complex, multi-topic documents
        - AI-powered intelligent splitting
        - Highest quality but slowest
        - Preserves context and relationships
        """
        return AgenticChunking(
            max_chunk_size=self.chunk_size,
        )
    
    def _create_fixed_strategy(self) -> FixedSizeChunking:
        """
        Create fixed-size chunking strategy.
        
        Best for: Simple content, fast processing
        - Fixed character/token limits
        - Fastest but may break context
        """
        return FixedSizeChunking(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
    
    def _create_document_strategy(self) -> DocumentChunking:
        """
        Create document chunking strategy.
        
        Best for: Structured documents
        - Respects document boundaries
        - Simple and predictable
        """
        return DocumentChunking(
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
    
    def _create_hybrid_strategy(
        self,
        file_path: Optional[Path],
        mime_type: Optional[str],
    ) -> ChunkingStrategy:
        """
        Create hybrid chunking strategy.
        
        Combines multiple strategies for best results:
        1. First pass: Recursive for structure
        2. Refinement: Semantic for quality (if available)
        
        For now, returns the best single strategy.
        Future: Implement true multi-pass chunking.
        """
        # For hybrid, prefer semantic if available, otherwise recursive
        if self.embedder:
            logger.info("Hybrid strategy: using SEMANTIC")
            return self._create_semantic_strategy()
        else:
            logger.info("Hybrid strategy: using RECURSIVE (no embedder)")
            return self._create_recursive_strategy()


__all__ = ["ChunkingStrategySelector"]