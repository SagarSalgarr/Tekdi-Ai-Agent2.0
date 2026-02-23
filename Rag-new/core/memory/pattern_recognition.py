"""Pattern recognition for learning user preferences and common questions."""

import logging
from typing import List, Dict, Any
from collections import Counter

logger = logging.getLogger(__name__)


class PatternRecognizer:
    """Recognize patterns in questions and user behavior."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.question_cache: Dict[str, int] = Counter()
    
    def record_question(self, question: str) -> None:
        """Record a question for pattern analysis."""
        normalized = question.lower().strip()
        self.question_cache[normalized] += 1
    
    def get_common_questions(self, top_n: int = 10) -> List[tuple]:
        """Get most common questions."""
        return self.question_cache.most_common(top_n)
    
    def is_similar_to_cached(self, question: str, threshold: float = 0.8) -> bool:
        """Check if question is similar to a previously asked one."""
        # Simple implementation - can be enhanced with semantic similarity
        normalized = question.lower().strip()
        return normalized in self.question_cache
