"""
Context manager for intelligent context handling.

Manages context windows, determines when to retrieve, and implements
context compression/distillation strategies.
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class ContextManager:
    """Manages conversation context and determines retrieval necessity."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_context_length = config.get("max_context_length", 4000)
        self.context_window_tokens = config.get("context_window_tokens", 2000)
    
    async def should_retrieve(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> bool:
        """
        Determine if external retrieval is needed for this query.
        
        Context Awareness Gate: decide if the query can be answered from
        conversation history or requires external knowledge.
        """
        # Simple heuristic: if query mentions specific topics/entities, retrieve
        retrieval_keywords = [
            "what", "how", "why", "when", "where", "who",
            "explain", "describe", "tell me about", "information"
        ]
        
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in retrieval_keywords)
    
    def compress_context(
        self,
        context: List[str],
        max_length: Optional[int] = None
    ) -> str:
        """
        Compress context to fit within token limits.
        
        Uses simple truncation for now. Can be enhanced with:
        - Extractive summarization
        - Sentence importance scoring
        - LLM-based compression
        """
        max_length = max_length or self.max_context_length
        combined = "\n\n".join(context)
        
        if len(combined) <= max_length:
            return combined
        
        # Truncate and add indicator
        return combined[:max_length] + "\n[... content truncated ...]"
