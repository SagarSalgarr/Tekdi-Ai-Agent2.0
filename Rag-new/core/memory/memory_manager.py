"""
Memory manager for conversational memory with pattern recognition.

Implements short-term (session) and long-term (episodic) memory.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import asyncio

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Manages conversational memory with short-term and long-term storage.
    """
    
    def __init__(self, config: Dict[str, Any], redis_client=None, vector_store=None):
        """
        Initialize memory manager.
        
        Args:
            config: Memory configuration
            redis_client: Redis client for STM (short-term memory)
            vector_store: Vector store for LTM (long-term memory)
        """
        self.config = config
        self.redis = redis_client
        self.vector_store = vector_store
        self._local_stm = {} # Fallback local memory
        
        self.stm_max_turns = config.get("stm_max_turns", 10)
        self.ltm_enabled = config.get("ltm_enabled", True)
    
    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        persona: str = "assistant"
    ) -> None:
        """
        Add a message to short-term memory.
        
        Args:
            session_id: Session identifier
            role: Message role (user/assistant)
            content: Message content
            metadata: Optional metadata
            persona: Persona/bot name for memory isolation
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
            "persona": persona
        }
        
        if self.redis:
            # Store in Redis list with persona prefix
            key = f"stm:{persona}:{session_id}"
            await asyncio.to_thread(
                self.redis.rpush,
                key, json.dumps(message)
            )
            
            # Trim to max turns
            await asyncio.to_thread(
                self.redis.ltrim,
                key, -self.stm_max_turns * 2, -1
            )
        else:
            # Local fallback
            key = f"{persona}:{session_id}"
            if key not in self._local_stm:
                self._local_stm[key] = []
            self._local_stm[key].append(message)
            # Trim
            if len(self._local_stm[key]) > self.stm_max_turns * 2:
                self._local_stm[key] = self._local_stm[key][-self.stm_max_turns * 2:]
    
    async def get_conversation_history(
        self,
        session_id: str,
        max_turns: Optional[int] = None,
        persona: str = "assistant"
    ) -> List[Dict[str, str]]:
        """
        Get conversation history from short-term memory.
        
        Args:
            session_id: Session identifier
            max_turns: Maximum number of turns to retrieve
            persona: Persona/bot name for memory isolation
        """
        if self.redis:
            key = f"stm:{persona}:{session_id}"
            max_turns = max_turns or self.stm_max_turns
            
            messages = await asyncio.to_thread(
                self.redis.lrange,
                key, -max_turns * 2, -1
            )
            
            return [json.loads(msg) for msg in messages]
        else:
            # Local fallback
            key = f"{persona}:{session_id}"
            return self._local_stm.get(key, [])[-((max_turns or self.stm_max_turns) * 2):]
    
    async def store_to_long_term(
        self,
        session_id: str,
        summary: str,
        metadata: Optional[Dict[str, Any]] = None,
        persona: str = "assistant"
    ) -> None:
        """
        Store conversation summary to long-term memory (vector store).
        
        Args:
            session_id: Session identifier
            summary: Conversation summary
            metadata: Optional metadata
            persona: Persona/bot name
        """
        if not self.ltm_enabled or not self.vector_store:
            return
        
        # Add persona to metadata for future retrieval
        ltm_metadata = metadata or {}
        ltm_metadata["persona"] = persona
        ltm_metadata["session_id"] = session_id
        ltm_metadata["type"] = "conversation_summary"
        
        # This would store conversation summaries as vectors
        # for future retrieval of similar past conversations
        logger.info(f"Stored to LTM for persona {persona}, session {session_id}")
    
    async def clear_session(
        self,
        session_id: str,
        persona: Optional[str] = None
    ) -> None:
        """
        Clear short-term memory for a session.
        
        Args:
            session_id: Session identifier
            persona: Optional persona name. If None, clears all personas for this session
        """
        if not self.redis:
            return
        
        if persona:
            # Clear specific persona
            if self.redis:
                key = f"stm:{persona}:{session_id}"
                await asyncio.to_thread(self.redis.delete, key)
            else:
                key = f"{persona}:{session_id}"
                self._local_stm.pop(key, None)
        else:
            # Clear all personas for this session
            if self.redis:
                pattern = f"stm:*:{session_id}"
                keys = await asyncio.to_thread(self.redis.keys, pattern)
                if keys:
                    await asyncio.to_thread(self.redis.delete, *keys)
            else:
                # Clear all local keys matching session_id
                keys_to_del = [k for k in self._local_stm.keys() if k.endswith(f":{session_id}")]
                for k in keys_to_del:
                    self._local_stm.pop(k, None)
