"""
Hybrid retriever orchestrating dense and sparse search with reranking.

This is the main retrieval engine that combines multiple search strategies.
"""

import logging
from typing import List, Dict, Any, Optional
import asyncio

from core.retrieval.qdrant_client import QdrantVectorStore, SearchResult
from core.retrieval.dense_encoder import DenseEncoder
from core.retrieval.sparse_encoder import SparseEncoder
from core.retrieval.document_chunker import DocumentChunker

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining semantic and keyword search with reranking.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize hybrid retriever.
        
        Args:
            config: Configuration for retrieval components
        """
        self.config = config
        
        # Initialize components
        self.vector_store = QdrantVectorStore(config.get("qdrant", {}))
        self.dense_encoder = DenseEncoder(config.get("dense_encoder", {}))
        self.sparse_encoder = SparseEncoder(config.get("sparse_encoder", {}))
        self.chunker = DocumentChunker(config.get("chunker", {}))
        
        # Retrieval parameters
        self.top_k = config.get("top_k", 5)
        self.hybrid_alpha = config.get("hybrid_alpha", 0.7)
        self.enable_reranking = config.get("enable_reranking", True)
        
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize all retrieval components."""
        if self._initialized:
            return
        
        logger.info("Initializing Hybrid Retriever...")
        
        await asyncio.gather(
            self.vector_store.initialize(),
            self.dense_encoder.initialize()
        )
        
        self._initialized = True
        logger.info("Hybrid Retriever initialized")
    
    async def ingest_documents(
        self,
        documents: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """
        Ingest documents into the vector store.
        
        Args:
            documents: List of document texts
            metadata_list: Optional metadata for each document
            
        Returns:
            Number of chunks added
        """
        if not metadata_list:
            metadata_list = [{}] * len(documents)
        
        # Chunk all documents
        all_chunks = []
        all_chunk_metadata = []
        
        for doc, metadata in zip(documents, metadata_list):
            chunks = self.chunker.chunk_text(doc, metadata)
            for chunk in chunks:
                all_chunks.append(chunk["text"])
                all_chunk_metadata.append(chunk["metadata"])
        
        if not all_chunks:
            logger.warning("No chunks generated from documents")
            return 0
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks...")
        dense_embeddings = await self.dense_encoder.embed(all_chunks)
        
        # Fit sparse encoder if not already fitted
        if not self.sparse_encoder.vocabulary:
            self.sparse_encoder.fit(all_chunks)
        
        sparse_embeddings = self.sparse_encoder.encode_batch(all_chunks)
        
        # Add to vector store
        await self.vector_store.add_documents(
            chunks=all_chunks,
            dense_embeddings=dense_embeddings,
            sparse_embeddings=sparse_embeddings,
            metadata=all_chunk_metadata
        )
        
        logger.info(f"Ingested {len(documents)} documents ({len(all_chunks)} chunks)")
        return len(all_chunks)
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        search_type: str = "hybrid",
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results (uses default if not specified)
            search_type: 'hybrid', 'dense', or 'sparse'
            filters: Optional metadata filters
            
        Returns:
            List of search results
        """
        top_k = top_k or self.top_k
        
        if search_type == "dense":
            return await self._dense_retrieve(query, top_k, filters)
        elif search_type == "sparse":
            return await self._sparse_retrieve(query, top_k, filters)
        else:  # hybrid
            return await self._hybrid_retrieve(query, top_k, filters)
    
    async def _dense_retrieve(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Perform dense (semantic) retrieval."""
        query_vector = await self.dense_encoder.embed_single(query)
        results = await self.vector_store.dense_search(
            query_vector=query_vector,
            top_k=top_k,
            filter_conditions=filters
        )
        return results
    
    async def _sparse_retrieve(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Perform sparse (keyword) retrieval."""
        query_sparse = self.sparse_encoder.encode(query)
        results = await self.vector_store.sparse_search(
            query_sparse_vector=query_sparse,
            top_k=top_k,
            filter_conditions=filters
        )
        return results
    
    async def _hybrid_retrieve(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Perform hybrid retrieval with RRF fusion."""
        # Generate query vectors
        query_dense_task = self.dense_encoder.embed_single(query)
        query_sparse = self.sparse_encoder.encode(query)
        
        query_dense = await query_dense_task
        
        # Hybrid search
        results = await self.vector_store.hybrid_search(
            query_dense=query_dense,
            query_sparse=query_sparse,
            top_k=top_k,
            alpha=self.hybrid_alpha,
            filter_conditions=filters
        )
        
        # Optional reranking
        if self.enable_reranking and len(results) > 1:
            results = await self._rerank(query, results)
        
        return results
    
    async def _rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """
        Rerank results using cross-encoder (if available).
        
        For now, this is a placeholder that returns results as-is.
        Can be enhanced with actual cross-encoder models like:
        - sentence-transformers/ms-marco-MiniLM-L-12-v2
        - cross-encoder/ms-marco-TinyBERT-L-2-v2
        
        Args:
            query: Query text
            results: Initial search results
            top_k: Number of results to keep
            
        Returns:
            Reranked results
        """
        # TODO: Implement cross-encoder reranking
        # For now, return as-is
        if top_k:
            return results[:top_k]
        return results
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics."""
        collection_info = await self.vector_store.get_collection_info()
        return {
            "collection": collection_info,
            "sparse_vocabulary_size": len(self.sparse_encoder.vocabulary),
            "dense_model": self.dense_encoder.model_name,
        }
