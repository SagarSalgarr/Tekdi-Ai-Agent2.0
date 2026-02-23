"""
Sparse vector encoder for keyword-based search (BM25-like).

Generates sparse vectors compatible with Qdrant's sparse vector index.
"""

import logging
from typing import Dict, List, Any, Optional
from collections import Counter
import math
import re

logger = logging.getLogger(__name__)


class SparseEncoder:
    """
    Sparse vector encoder using TF-IDF-like weighting for keyword search.
    
    This creates sparse vectors compatible with Qdrant's BM42 algorithm.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize sparse encoder.
        
        Args:
            config: Optional configuration
        """
        self.config = config or {}
        self.vocabulary: Dict[str, int] = {}
        self.idf_scores: Dict[str, float] = {}
        self.doc_count = 0
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        # Simple tokenization: lowercase, remove special chars, split
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
        
        # Remove very short tokens
        tokens = [t for t in tokens if len(t) > 2]
        
        return tokens
    
    def fit(self, documents: List[str]) -> None:
        """
        Fit the encoder on a corpus to learn vocabulary and IDF scores.
        
        Args:
            documents: List of documents for training
        """
        self.doc_count = len(documents)
        
        # Count document frequency for each term
        df_counter: Dict[str, int] = {}
        
        for doc in documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                df_counter[token] = df_counter.get(token, 0) + 1
        
        # Build vocabulary and calculate IDF
        for idx, (token, df) in enumerate(sorted(df_counter.items())):
            self.vocabulary[token] = idx
            # IDF = log(N / df)
            self.idf_scores[token] = math.log((self.doc_count + 1) / (df + 1))
        
        logger.info(f"Sparse encoder fitted on {self.doc_count} documents, "
                   f"vocabulary size: {len(self.vocabulary)}")
    
    def encode(self, text: str) -> Dict[str, Any]:
        """
        Encode text into sparse vector format.
        
        Args:
            text: Text to encode
            
        Returns:
            Sparse vector dict with 'indices' and 'values'
        """
        tokens = self._tokenize(text)
        
        # Count term frequencies
        tf_counter = Counter(tokens)
        
        # Calculate TF-IDF scores
        indices = []
        values = []
        
        for token, tf in tf_counter.items():
            if token in self.vocabulary:
                idx = self.vocabulary[token]
                idf = self.idf_scores.get(token, 1.0)
                
                # TF-IDF score
                score = tf * idf
                
                indices.append(idx)
                values.append(score)
        
        return {
            "indices": indices,
            "values": values
        }
    
    def encode_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Encode multiple texts into sparse vectors.
        
        Args:
            texts: List of texts to encode
            
        Returns:
            List of sparse vector dicts
        """
        return [self.encode(text) for text in texts]
