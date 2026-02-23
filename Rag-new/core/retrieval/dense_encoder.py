"""
Dense vector encoder for semantic search.

Provides pluggable embedding generation using sentence transformers
or other embedding models.
"""

import logging
from typing import List, Optional, Dict, Any
import asyncio

logger = logging.getLogger(__name__)


class DenseEncoder:
    """
    Dense vector encoder for semantic embeddings.
    
    Supports multiple embedding backends through a plugin interface.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize dense encoder.
        
        Args:
            config: Configuration with model settings
        """
        self.config = config
        self.model_name = config.get("model", "all-MiniLM-L6-v2")
        self.model_type = config.get("type", "sentence_transformers")
        self.dimension = config.get("dimension", 384)
        
        self.model = None
    
    async def initialize(self) -> None:
        """Initialize the embedding model."""
        if self.model_type == "sentence_transformers":
            await self._init_sentence_transformers()
        elif self.model_type == "openai":
            await self._init_openai()
        elif self.model_type == "huggingface":
            await self._init_huggingface()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        logger.info(f"Initialized {self.model_type} encoder: {self.model_name}")
    
    async def _init_sentence_transformers(self) -> None:
        """Initialize Sentence Transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            # Load model in thread to avoid blocking
            self.model = await asyncio.to_thread(
                SentenceTransformer,
                self.model_name
            )
        except ImportError:
            logger.error("sentence-transformers not installed. "
                        "Install with: pip install sentence-transformers")
            raise
    
    async def _init_openai(self) -> None:
        """Initialize OpenAI embeddings."""
        try:
            from openai import AsyncOpenAI
            
            api_key = self.config.get("api_key")
            self.model = AsyncOpenAI(api_key=api_key)
            self.model_name = self.config.get("model", "text-embedding-3-small")
        except ImportError:
            logger.error("openai not installed. Install with: pip install openai")
            raise
    
    async def _init_huggingface(self) -> None:
        """Initialize HuggingFace transformers model."""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            self.tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained,
                self.model_name
            )
            self.model = await asyncio.to_thread(
                AutoModel.from_pretrained,
                self.model_name
            )
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
        except ImportError:
            logger.error("transformers not installed. "
                        "Install with: pip install transformers torch")
            raise
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if self.model_type == "sentence_transformers":
            return await self._embed_sentence_transformers(texts)
        elif self.model_type == "openai":
            return await self._embed_openai(texts)
        elif self.model_type == "huggingface":
            return await self._embed_huggingface(texts)
    
    async def _embed_sentence_transformers(
        self,
        texts: List[str]
    ) -> List[List[float]]:
        """Generate embeddings using Sentence Transformers."""
        embeddings = await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return embeddings.tolist()
    
    async def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        response = await self.model.embeddings.create(
            model=self.model_name,
            input=texts
        )
        return [item.embedding for item in response.data]
    
    async def _embed_huggingface(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using HuggingFace transformers."""
        import torch
        
        def _encode():
            # Tokenize
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**encoded)
            
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings.cpu().numpy()
        
        embeddings = await asyncio.to_thread(_encode)
        return embeddings.tolist()
    
    async def embed_single(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        embeddings = await self.embed([text])
        return embeddings[0]
