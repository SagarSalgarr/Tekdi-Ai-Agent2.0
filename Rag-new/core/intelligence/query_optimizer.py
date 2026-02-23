"""Query optimization with rewriting and expansion."""

import logging
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)


class QueryOptimizer:
    """Optimize queries for better retrieval."""
    
    def __init__(self, config: Dict[str, Any], llm_plugin):
        self.config = config
        self.llm = llm_plugin
    
    async def optimize_query(self, query: str) -> str:
        """Rewrite query for better retrieval."""
        prompt = f"""Rewrite the following query to be more specific and effective for document search:

Original Query: {query}

Rewritten Query:"""
        
        try:
            optimized = await self.llm.generate(
                prompt=prompt,
                temperature=0.3,
                max_tokens=100
            )
            return optimized.strip()
        except:
            return query
    
    async def generate_multi_queries(self, query: str, n: int = 3) -> List[str]:
        """Generate multiple query variations for comprehensive search."""
        prompt = f"""Generate {n} different ways to ask the following question:

Original: {query}

Variations (one per line):"""
        
        try:
            response = await self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                max_tokens=200
            )
            queries = [q.strip() for q in response.split("\n") if q.strip()]
            return queries[:n]
        except:
            return [query]
