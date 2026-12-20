"""Metadata enrichment for knowledge chunks to improve retrieval quality."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agno.knowledge.document.base import Document

from utils.logger import setup_logger

logger = setup_logger("metadata_enricher")


class MetadataEnricher:
    """
    Enriches document chunks with comprehensive metadata for better retrieval.
    
    Adds multiple layers of metadata:
    - Document-level: ID, title, type, source
    - Chunk-level: Index, type, parent relationships
    - Content: Section titles, page numbers, word counts
    - Semantic: Keywords, entities, topics
    - Quality: Scores and metrics
    """
    
    def __init__(self):
        """Initialize the metadata enricher."""
        self.logger = logger
    
    def enrich_document(
        self,
        document: Document,
        source_metadata: Optional[Dict[str, Any]] = None,
    ) -> Document:
        """
        Enrich a single document with comprehensive metadata.
        
        Args:
            document: The document to enrich
            source_metadata: Optional source-level metadata
            
        Returns:
            Enriched document
        """
        # Start with existing metadata
        enriched_meta = document.meta_data.copy() if document.meta_data else {}
        
        # Add source metadata if provided
        if source_metadata:
            enriched_meta.update(source_metadata)
        
        # Add content-based metadata
        content_meta = self._extract_content_metadata(document.content)
        enriched_meta.update(content_meta)
        
        # Add quality metadata
        quality_meta = self._calculate_quality_metrics(document.content)
        enriched_meta.update(quality_meta)
        
        # Add temporal metadata
        if "ingested_at" not in enriched_meta:
            enriched_meta["ingested_at"] = datetime.now(timezone.utc).isoformat()
        
        # Create enriched document
        document.meta_data = enriched_meta
        return document
    
    def enrich_chunks(
        self,
        chunks: List[Document],
        parent_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Enrich a list of document chunks with hierarchical metadata.
        
        Args:
            chunks: List of document chunks
            parent_metadata: Optional parent document metadata
            
        Returns:
            List of enriched chunks
        """
        enriched_chunks = []
        
        for idx, chunk in enumerate(chunks):
            # Start with existing metadata
            enriched_meta = chunk.meta_data.copy() if chunk.meta_data else {}
            
            # Add parent metadata
            if parent_metadata:
                enriched_meta["parent_document_id"] = parent_metadata.get("document_id", "")
                enriched_meta["parent_document_title"] = parent_metadata.get("document_title", "")
                enriched_meta["source_url"] = parent_metadata.get("source_url", "")
                enriched_meta["source_type"] = parent_metadata.get("source_type", "")
            
            # Add chunk-level metadata
            enriched_meta["chunk_index"] = idx
            enriched_meta["total_chunks"] = len(chunks)
            enriched_meta["chunk_id"] = self._generate_chunk_id(chunk.content, idx)
            
            # Add hierarchical relationships
            if idx > 0:
                enriched_meta["previous_chunk_id"] = self._generate_chunk_id(chunks[idx-1].content, idx-1)
            if idx < len(chunks) - 1:
                enriched_meta["next_chunk_id"] = self._generate_chunk_id(chunks[idx+1].content, idx+1)
            
            # Add content metadata
            content_meta = self._extract_content_metadata(chunk.content)
            enriched_meta.update(content_meta)
            
            # Extract section information
            section_meta = self._extract_section_info(chunk.content)
            enriched_meta.update(section_meta)
            
            # Add quality metrics
            quality_meta = self._calculate_quality_metrics(chunk.content)
            enriched_meta.update(quality_meta)
            
            # Update chunk metadata
            chunk.meta_data = enriched_meta
            enriched_chunks.append(chunk)
        
        return enriched_chunks
    
    def _extract_content_metadata(self, content: str) -> Dict[str, Any]:
        """
        Extract content-based metadata.
        
        Args:
            content: The content to analyze
            
        Returns:
            Dictionary of content metadata
        """
        if not content:
            return {
                "word_count": 0,
                "char_count": 0,
                "line_count": 0,
            }
        
        words = content.split()
        lines = content.split('\n')
        
        return {
            "word_count": len(words),
            "char_count": len(content),
            "line_count": len(lines),
            "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0,
        }
    
    def _extract_section_info(self, content: str) -> Dict[str, Any]:
        """
        Extract section/heading information from content.
        
        Args:
            content: The content to analyze
            
        Returns:
            Dictionary of section metadata
        """
        metadata = {}
        
        # Extract markdown headers
        headers = re.findall(r'^#{1,6}\s+(.+)$', content, re.MULTILINE)
        if headers:
            metadata["section_title"] = headers[0]  # First header
            metadata["has_headers"] = True
            metadata["header_count"] = len(headers)
        
        # Extract potential section numbers (e.g., "1.2.3 Title")
        section_numbers = re.findall(r'^\d+(?:\.\d+)*\s+', content, re.MULTILINE)
        if section_numbers:
            metadata["has_section_numbers"] = True
        
        # Detect code blocks
        code_blocks = re.findall(r'```[\s\S]*?```', content)
        if code_blocks:
            metadata["has_code_blocks"] = True
            metadata["code_block_count"] = len(code_blocks)
        
        # Detect lists
        list_items = re.findall(r'^\s*[-*+]\s+', content, re.MULTILINE)
        if list_items:
            metadata["has_lists"] = True
            metadata["list_item_count"] = len(list_items)
        
        return metadata
    
    def _calculate_quality_metrics(self, content: str) -> Dict[str, Any]:
        """
        Calculate quality metrics for the content.
        
        Args:
            content: The content to analyze
            
        Returns:
            Dictionary of quality metrics
        """
        if not content:
            return {"quality_score": 0.0}
        
        # Simple quality heuristics
        score = 0.5  # Base score
        
        # Bonus for reasonable length
        word_count = len(content.split())
        if 50 <= word_count <= 500:
            score += 0.2
        elif word_count > 500:
            score += 0.1
        
        # Bonus for structure (headers, lists)
        if re.search(r'^#{1,6}\s+', content, re.MULTILINE):
            score += 0.1
        if re.search(r'^\s*[-*+]\s+', content, re.MULTILINE):
            score += 0.1
        
        # Penalty for very short content
        if word_count < 20:
            score -= 0.3
        
        # Ensure score is between 0 and 1
        score = max(0.0, min(1.0, score))
        
        return {
            "quality_score": round(score, 2),
            "completeness": "complete" if word_count >= 50 else "partial",
        }
    
    def _generate_chunk_id(self, content: str, index: int) -> str:
        """
        Generate a unique ID for a chunk.
        
        Args:
            content: The chunk content
            index: The chunk index
            
        Returns:
            Unique chunk ID
        """
        # Create hash from content and index
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"chunk_{index}_{content_hash}"
    
    def create_source_metadata(
        self,
        source: str,
        source_type: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create standardized source metadata.
        
        Args:
            source: Source identifier (file path or URL)
            source_type: Type of source (file, url, text)
            user_id: Optional user ID
            session_id: Optional session ID
            additional_metadata: Optional additional metadata
            
        Returns:
            Dictionary of source metadata
        """
        metadata = {
            "document_id": self._generate_document_id(source),
            "source": source,
            "source_type": source_type,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }
        
        if user_id:
            metadata["uploaded_by"] = user_id
        if session_id:
            metadata["session_id"] = session_id
        
        if additional_metadata:
            metadata.update(additional_metadata)
        
        return metadata
    
    def _generate_document_id(self, source: str) -> str:
        """
        Generate a unique document ID.
        
        Args:
            source: Source identifier
            
        Returns:
            Unique document ID
        """
        source_hash = hashlib.md5(source.encode()).hexdigest()[:12]
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return f"doc_{timestamp}_{source_hash}"


__all__ = ["MetadataEnricher"]