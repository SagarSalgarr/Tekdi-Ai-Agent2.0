"""
Main RAG service orchestrator.

Coordinates all components: retrieval, intelligence, memory, and plugins.
"""

import logging
from typing import Dict, Any, List, Optional
import yaml
import os
from pathlib import Path

from core.plugins.plugin_manager import PluginManager, PluginType
from core.retrieval.hybrid_retriever import HybridRetriever
from core.intelligence.intelligent_agent import IntelligentAgent
from core.memory.memory_manager import MemoryManager
from core.memory.pattern_recognition import PatternRecognizer
from core.prompts import PersonaRegistry, get_persona, get_index_for_persona, get_persona_context

logger = logging.getLogger(__name__)


class RAGService:
    """
    Main RAG service coordinating all components.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize RAG service.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.plugin_manager = PluginManager(self.config)
        self.retriever = HybridRetriever(self.config.get("retrieval", {}))
        self.memory_manager = None
        self.pattern_recognizer = PatternRecognizer(self.config.get("memory", {}))
        self.agent = None
        
        self._initialized = False
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file with environment variable substitution."""
        with open(config_path, 'r') as f:
            config_str = f.read()
        
        # Replace environment variables
        import re
        def replace_env(match):
            var_name = match.group(1)
            return os.getenv(var_name, f"${{{var_name}}}")
        
        config_str = re.sub(r'\$\{([^}]+)\}', replace_env, config_str)
        
        return yaml.safe_load(config_str)
    
    async def initialize(self) -> None:
        """Initialize all service components."""
        if self._initialized:
            return
        
        logger.info("Initializing RAG Service...")
        
        # Initialize plugin manager and load plugins
        await self.plugin_manager.initialize()
        
        # Initialize retriever
        await self.retriever.initialize()
        
        # Get LLM plugin for agent
        llm_plugin = await self.plugin_manager.get_plugin(PluginType.LLM)
        if not llm_plugin:
            raise RuntimeError("No LLM plugin available")
        
        # Initialize intelligent agent
        self.agent = IntelligentAgent(
            self.config.get("intelligence", {}),
            llm_plugin
        )
        
        # Initialize memory (with Redis if available)
        try:
            import redis.asyncio as redis
            redis_config = self.config.get("memory", {})
            redis_client = redis.Redis(
                host=redis_config.get("redis_host", "localhost"),
                port=redis_config.get("redis_port", 6379),
                decode_responses=True
            )
            self.memory_manager = MemoryManager(
                redis_config,
                redis_client=redis_client
            )
        except ImportError:
            logger.warning("Redis not available, memory features disabled")
            self.memory_manager = MemoryManager(self.config.get("memory", {}))
        
        self._initialized = True
        logger.info("RAG Service initialized successfully")
    
    async def chat(
        self,
        query: str,
        session_id: str = "default",
        filters: Optional[Dict[str, Any]] = None,
        persona: str = "assistant"
    ) -> Dict[str, Any]:
        """
        Process a chat query with full RAG pipeline.
        
        Args:
            query: User query
            session_id: Session identifier for memory
            filters: Optional metadata filters for retrieval
            persona: Bot persona/name for routing to correct index and prompts
            
        Returns:
            Response dictionary with answer and metadata
        """
        # Validate persona
        if not PersonaRegistry.validate_persona(persona):
            return {
                "type": "error",
                "message": f"Unknown persona: {persona}. Available: {PersonaRegistry.list_personas()}"
            }
        
        # Get persona configuration
        persona_config = get_persona(persona)
        persona_ctx = get_persona_context(persona)
        if not self._initialized:
            await self.initialize()
        
        # Record question pattern
        self.pattern_recognizer.record_question(query)
        
        # Get conversation history for this persona
        conversation_history = await self.memory_manager.get_conversation_history(
            session_id,
            persona=persona
        )
        
        # Retrieve relevant documents from persona-specific index
        index_name = get_index_for_persona(persona)
        logger.info(f"[{persona}] Retrieving from index '{index_name}' for query: {query[:100]}")
        
        # Add persona filter to ensure we only search this persona's documents
        persona_filters = filters or {}
        persona_filters["persona"] = persona
        
        search_results = await self.retriever.retrieve(
            query=query,
            filters=persona_filters,
            collection_name=index_name  # Use persona-specific collection
        )
        
        # Convert search results to dict format
        retrieved_docs = [
            {
                "text": result.text,
                "score": result.score,
                "metadata": result.metadata
            }
            for result in search_results
        ]
        
        # Analyze context with intelligent agent
        decision = await self.agent.analyze_context(
            query=query,
            retrieved_docs=retrieved_docs,
            conversation_history=conversation_history
        )
        
        # Handle different decisions
        if decision.action == "clarify":
            # Need clarification
            await self.memory_manager.add_message(
                session_id, "user", query, persona=persona
            )
            
            return {
                "type": "clarification_needed",
                "questions": [
                    {
                        "question": q.question,
                        "reason": q.reason,
                        "category": q.category
                    }
                    for q in decision.clarification_questions
                ],
                "confidence": decision.confidence,
                "reasoning": decision.reasoning
            }
        
        elif decision.action == "cannot_answer":
            # Cannot answer
            response = "I don't have enough information to answer that question reliably."
            await self.memory_manager.add_message(session_id, "user", query, persona=persona)
            await self.memory_manager.add_message(session_id, "assistant", response, persona=persona)
            
            return {
                "type": "no_answer",
                "message": response,
                "confidence": decision.confidence,
                "reasoning": decision.reasoning
            }
        
        else:  # answer
            # Generate answer
            logger.info("Generating answer with intelligent agent")
            answer = await self.agent.generate_answer(
                query=query,
                retrieved_docs=retrieved_docs,
                conversation_history=conversation_history
            )
            
            # Store in memory with persona context
            await self.memory_manager.add_message(
                session_id, "user", query,
                metadata={"persona": persona},
                persona=persona
            )
            await self.memory_manager.add_message(
                session_id, "assistant", answer,
                metadata={
                    "persona": persona,
                    "confidence": decision.confidence,
                    "tags": persona_ctx.get("tags", [])
                },
                persona=persona
            )
            
            return {
                "type": "answer",
                "answer": answer,
                "sources": [
                    {
                        "text": doc["text"][:200] + "...",
                        "source": doc["metadata"].get("source", "Unknown"),
                        "score": doc["score"]
                    }
                    for doc in retrieved_docs[:3]
                ],
                "confidence": decision.confidence
            }
    
    async def ingest_document(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Ingest a document into the knowledge base.
        
        Args:
            text: Document text
            metadata: Optional metadata
            
        Returns:
            Number of chunks created
        """
        if not self._initialized:
            await self.initialize()
        
        return await self.retriever.ingest_documents(
            documents=[text],
            metadata_list=[metadata] if metadata else None
        )
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get service statistics."""
        retrieval_stats = await self.retriever.get_stats()
        
        return {
            "retrieval": retrieval_stats,
            "common_questions": self.pattern_recognizer.get_common_questions(5)
        }
    
    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self.plugin_manager:
            await self.plugin_manager.cleanup()
