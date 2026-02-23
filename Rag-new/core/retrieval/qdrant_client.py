"""
Qdrant vector database client for hybrid search (dense + sparse vectors).

Implements semantic chunking, metadata filtering, and RRF fusion for combining
keyword-based and semantic search results.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SparseVectorParams,
    SparseIndexParams,
)
import asyncio

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from hybrid search."""
    id: str
    score: float
    text: str
    metadata: Dict[str, Any]
    source: str  # 'dense', 'sparse', or 'hybrid'


class QdrantVectorStore:
    """
    Qdrant vector store with hybrid search capabilities.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Qdrant client.
        
        Args:
            config: Configuration with Qdrant settings
        """
        self.config = config
        self.host = config.get("host", "localhost")
        self.port = config.get("port", 6333)
        self.collection_name = config.get("collection", "rag_documents")
        self.dense_vector_size = config.get("dense_vector_size", 384)
        
        self.client = QdrantClient(host=self.host, port=self.port)
        self._collection_created = False
    
    async def initialize(self) -> None:
        """Initialize the Qdrant collection if it doesn't exist."""
        try:
            # Check if collection exists
            collections = await asyncio.to_thread(
                self.client.get_collections
            )
            
            collection_exists = any(
                col.name == self.collection_name 
                for col in collections.collections
            )
            
            if not collection_exists:
                await self._create_collection()
            
            self._collection_created = True
            logger.info(f"Qdrant collection '{self.collection_name}' ready")
        
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant collection: {e}")
            raise
    
    async def _create_collection(self) -> None:
        """Create a new collection with hybrid vector configuration."""
        await asyncio.to_thread(
            self.client.create_collection,
            collection_name=self.collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=self.dense_vector_size,
                    distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams()
                )
            }
        )
        logger.info(f"Created collection '{self.collection_name}' with hybrid vectors")
    
    async def add_documents(
        self,
        chunks: List[str],
        dense_embeddings: List[List[float]],
        sparse_embeddings: List[Dict[str, Any]],
        metadata: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Add documents to the collection with both dense and sparse vectors.
        
        Args:
            chunks: Text chunks
            dense_embeddings: Dense vector embeddings
            sparse_embeddings: Sparse vector embeddings (indices + values)
            metadata: Metadata for each chunk
            
        Returns:
            List of assigned point IDs
        """
        points = []
        point_ids = []
        
        for i, (chunk, dense, sparse, meta) in enumerate(
            zip(chunks, dense_embeddings, sparse_embeddings, metadata)
        ):
            # Generate unique ID
            point_id = self._generate_id(chunk, meta)
            point_ids.append(point_id)
            
            # Create point with hybrid vectors
            point = PointStruct(
                id=point_id,
                vector={
                    "dense": dense,
                    "sparse": sparse
                },
                payload={
                    "text": chunk,
                    **meta
                }
            )
            points.append(point)
        
        # Batch upsert
        await asyncio.to_thread(
            self.client.upsert,
            collection_name=self.collection_name,
            points=points
        )
        
        logger.info(f"Added {len(points)} documents to Qdrant")
        return point_ids
    
    def _generate_id(self, text: str, metadata: Dict[str, Any]) -> str:
        """Generate a unique ID for a document chunk."""
        content = f"{text}_{metadata.get('source', '')}_{metadata.get('chunk_index', '')}"
        return hashlib.sha256(content.encode()).hexdigest()
    
    async def dense_search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform dense vector (semantic) search.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_conditions: Optional metadata filters
            
        Returns:
            List of search results
        """
        query_filter = self._build_filter(filter_conditions) if filter_conditions else None
        
        results = await asyncio.to_thread(
            self.client.search,
            collection_name=self.collection_name,
            query_vector=("dense", query_vector),
            limit=top_k,
            query_filter=query_filter
        )
        
        return [
            SearchResult(
                id=str(result.id),
                score=result.score,
                text=result.payload.get("text", ""),
                metadata={k: v for k, v in result.payload.items() if k != "text"},
                source="dense"
            )
            for result in results
        ]
    
    async def sparse_search(
        self,
        query_sparse_vector: Dict[str, Any],
        top_k: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform sparse vector (keyword) search.
        
        Args:
            query_sparse_vector: Sparse query vector (indices + values)
            top_k: Number of results to return
            filter_conditions: Optional metadata filters
            
        Returns:
            List of search results
        """
        query_filter = self._build_filter(filter_conditions) if filter_conditions else None
        
        results = await asyncio.to_thread(
            self.client.search,
            collection_name=self.collection_name,
            query_vector=("sparse", query_sparse_vector),
            limit=top_k,
            query_filter=query_filter
        )
        
        return [
            SearchResult(
                id=str(result.id),
                score=result.score,
                text=result.payload.get("text", ""),
                metadata={k: v for k, v in result.payload.items() if k != "text"},
                source="sparse"
            )
            for result in results
        ]
    
    async def hybrid_search(
        self,
        query_dense: List[float],
        query_sparse: Dict[str, Any],
        top_k: int = 5,
        alpha: float = 0.7,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining dense and sparse results using RRF.
        
        Args:
            query_dense: Dense query vector
            query_sparse: Sparse query vector
            top_k: Number of final results
            alpha: Balance between dense (1.0) and sparse (0.0) search
            filter_conditions: Optional metadata filters
            
        Returns:
            Fused and ranked search results
        """
        # Run both searches in parallel
        dense_results, sparse_results = await asyncio.gather(
            self.dense_search(query_dense, top_k * 2, filter_conditions),
            self.sparse_search(query_sparse, top_k * 2, filter_conditions)
        )
        
        # Apply Reciprocal Rank Fusion (RRF)
        fused_results = self._reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            alpha=alpha,
            k=60  # RRF constant
        )
        
        # Add source tag
        for result in fused_results[:top_k]:
            result.source = "hybrid"
        
        return fused_results[:top_k]
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        sparse_results: List[SearchResult],
        alpha: float = 0.7,
        k: int = 60
    ) -> List[SearchResult]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF formula: score = sum(1 / (k + rank_i))
        
        Args:
            dense_results: Results from dense search
            sparse_results: Results from sparse search
            alpha: Weight for dense results (sparse gets 1-alpha)
            k: RRF constant (typically 60)
            
        Returns:
            Fused and sorted results
        """
        # Calculate RRF scores
        rrf_scores: Dict[str, Tuple[float, SearchResult]] = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results, start=1):
            score = alpha * (1.0 / (k + rank))
            if result.id in rrf_scores:
                rrf_scores[result.id] = (
                    rrf_scores[result.id][0] + score,
                    result
                )
            else:
                rrf_scores[result.id] = (score, result)
        
        # Process sparse results
        for rank, result in enumerate(sparse_results, start=1):
            score = (1 - alpha) * (1.0 / (k + rank))
            if result.id in rrf_scores:
                rrf_scores[result.id] = (
                    rrf_scores[result.id][0] + score,
                    rrf_scores[result.id][1]  # Keep the result from first occurrence
                )
            else:
                rrf_scores[result.id] = (score, result)
        
        # Sort by RRF score
        sorted_results = sorted(
            rrf_scores.values(),
            key=lambda x: x[0],
            reverse=True
        )
        
        # Update scores and return
        final_results = []
        for rrf_score, result in sorted_results:
            result.score = rrf_score
            final_results.append(result)
        
        return final_results
    
    def _build_filter(self, conditions: Dict[str, Any]) -> Filter:
        """Build Qdrant filter from conditions."""
        must_conditions = []
        
        for key, value in conditions.items():
            must_conditions.append(
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            )
        
        return Filter(must=must_conditions) if must_conditions else None
    
    async def delete_collection(self) -> None:
        """Delete the collection."""
        await asyncio.to_thread(
            self.client.delete_collection,
            collection_name=self.collection_name
        )
        logger.info(f"Deleted collection '{self.collection_name}'")
    
    async def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        info = await asyncio.to_thread(
            self.client.get_collection,
            collection_name=self.collection_name
        )
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "indexed_vectors_count": info.indexed_vectors_count,
        }
