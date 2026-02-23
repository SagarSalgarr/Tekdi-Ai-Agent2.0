"""
Document chunking with semantic awareness.

Implements intelligent text splitting that preserves context and meaning.
"""

import logging
from typing import List, Dict, Any, Optional
import re

logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Semantic document chunker that splits text while preserving context.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize chunker.
        
        Args:
            config: Configuration with chunking parameters
        """
        self.chunk_size = config.get("chunk_size", 512)
        self.chunk_overlap = config.get("chunk_overlap", 50)
        self.min_chunk_size = config.get("min_chunk_size", 100)
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        # Try semantic chunking first (by paragraphs/sentences)
        chunks = self._semantic_chunk(text)
        
        # Add metadata
        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk_meta = {
                "chunk_index": idx,
                "total_chunks": len(chunks),
                **(metadata or {})
            }
            result.append({
                "text": chunk_text,
                "metadata": chunk_meta
            })
        
        return result
    
    def _semantic_chunk(self, text: str) -> List[str]:
        """
        Perform semantic chunking by paragraphs and sentences.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If paragraph itself is too large, split by sentences
            if len(paragraph) > self.chunk_size:
                # Flush current chunk if exists
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Split paragraph into sentences
                sentences = self._split_sentences(paragraph)
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) <= self.chunk_size:
                        current_chunk += sentence + " "
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + " "
            
            # If adding paragraph fits in current chunk
            elif len(current_chunk) + len(paragraph) <= self.chunk_size:
                current_chunk += paragraph + "\n\n"
            
            # Start new chunk
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph + "\n\n"
        
        # Add remaining chunk
        if current_chunk and len(current_chunk.strip()) >= self.min_chunk_size:
            chunks.append(current_chunk.strip())
        
        # Apply overlap if configured
        if self.chunk_overlap > 0:
            chunks = self._apply_overlap(chunks)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting (can be improved with spaCy/NLTK)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Apply overlap between chunks for context continuity."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i in range(len(chunks)):
            chunk = chunks[i]
            
            # Add overlap from previous chunk
            if i > 0:
                prev_words = chunks[i-1].split()
                overlap_text = " ".join(prev_words[-self.chunk_overlap:])
                chunk = overlap_text + " " + chunk
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
