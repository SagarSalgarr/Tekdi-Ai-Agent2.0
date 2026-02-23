"""
Intelligent agent with cross-questioning and reasoning capabilities.

This is the "brain" of the RAG system that determines when to ask clarifying
questions, verifies context sufficiency, and implements chain-of-thought reasoning.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json

logger = logging.getLogger(__name__)


class ContextSufficiency(str, Enum):
    """Context sufficiency levels."""
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    AMBIGUOUS = "ambiguous"
    CONFLICTING = "conflicting"


@dataclass
class ClarificationQuestion:
    """A generated clarification question."""
    question: str
    reason: str
    category: str  # 'scope', 'specificity', 'disambiguation', 'verification'


@dataclass
class AgentDecision:
    """Decision made by the intelligent agent."""
    action: str  # 'answer', 'clarify', 'search_more', 'cannot_answer'
    confidence: float
    reasoning: str
    clarification_questions: Optional[List[ClarificationQuestion]] = None
    suggested_answer: Optional[str] = None


class IntelligentAgent:
    """
    Agentic intelligence for the RAG system.
    
    Implements:
    - Context sufficiency analysis
    - Cross-questioning generation
    - Chain-of-thought reasoning
    - Self-verification
    """
    
    def __init__(self, config: Dict[str, Any], llm_plugin):
        """
        Initialize intelligent agent.
        
        Args:
            config: Configuration for intelligence settings
            llm_plugin: LLM plugin for generation
        """
        self.config = config
        self.llm = llm_plugin
        
        # Intelligence parameters
        self.max_clarification_questions = config.get(
            "max_clarification_questions", 3
        )
        self.context_sufficiency_threshold = config.get(
            "context_sufficiency_threshold", 0.75
        )
        self.enable_self_verification = config.get(
            "enable_self_verification", True
        )
        self.enable_chain_of_thought = config.get(
            "enable_chain_of_thought", True
        )
    
    async def analyze_context(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> AgentDecision:
        """
        Analyze if retrieved context is sufficient to answer the query.
        
        Args:
            query: User query
            retrieved_docs: Retrieved documents with scores
            conversation_history: Previous conversation turns
            
        Returns:
            AgentDecision with recommended action
        """
        # Build context for analysis
        context = self._build_context(retrieved_docs)
        history_context = self._build_history_context(conversation_history)
        
        # Analyze context sufficiency
        analysis_prompt = f"""Analyze if the provided context is sufficient to answer the user's question.

User Question: {query}

Retrieved Context:
{context}

{history_context}

Evaluate:
1. Does the context contain relevant information to answer the question?
2. Is there any ambiguity in the question that needs clarification?
3. Are there conflicting pieces of information?
4. Is the context specific enough?

Respond in JSON format:
{{
    "sufficiency": "sufficient|insufficient|ambiguous|conflicting",
    "confidence": 0.0-1.0,
    "reasoning": "explanation of your assessment",
    "missing_information": ["list of missing key information"],
    "ambiguities": ["list of ambiguities in the question"]
}}"""
        
        try:
            response = await self.llm.generate(
                prompt=analysis_prompt,
                temperature=0.3,
                max_tokens=500
            )
            
            # Parse response
            analysis = self._parse_json_response(response)
            
            # Make decision based on analysis
            return await self._make_decision(
                query=query,
                analysis=analysis,
                retrieved_docs=retrieved_docs
            )
        
        except Exception as e:
            logger.error(f"Context analysis failed: {e}")
            # Fallback: assume sufficient if we have results
            return AgentDecision(
                action="answer" if retrieved_docs else "cannot_answer",
                confidence=0.5,
                reasoning="Fallback decision due to analysis error"
            )
    
    async def _make_decision(
        self,
        query: str,
        analysis: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]]
    ) -> AgentDecision:
        """Make a decision based on context analysis."""
        sufficiency = analysis.get("sufficiency", "insufficient")
        confidence = analysis.get("confidence", 0.5)
        reasoning = analysis.get("reasoning", "")
        
        # If sufficient, suggest answering
        if sufficiency == "sufficient" and confidence >= self.context_sufficiency_threshold:
            return AgentDecision(
                action="answer",
                confidence=confidence,
                reasoning=reasoning
            )
        
        # If ambiguous or has specific issues, generate clarifying questions
        if sufficiency in ["ambiguous", "insufficient"] or analysis.get("ambiguities"):
            clarifications = await self._generate_clarification_questions(
                query=query,
                analysis=analysis
            )
            
            return AgentDecision(
                action="clarify",
                confidence=confidence,
                reasoning=reasoning,
                clarification_questions=clarifications
            )
        
        # If conflicting information
        if sufficiency == "conflicting":
            clarification = ClarificationQuestion(
                question="I found conflicting information. Could you specify which aspect you're most interested in?",
                reason="Conflicting information in retrieved documents",
                category="disambiguation"
            )
            return AgentDecision(
                action="clarify",
                confidence=confidence,
                reasoning=reasoning,
                clarification_questions=[clarification]
            )
        
        # If completely insufficient
        if not retrieved_docs or confidence < 0.3:
            return AgentDecision(
                action="cannot_answer",
                confidence=confidence,
                reasoning="Insufficient information to provide a reliable answer"
            )
        
        # Default: try to answer but with low confidence
        return AgentDecision(
            action="answer",
            confidence=confidence,
            reasoning=reasoning
        )
    
    async def _generate_clarification_questions(
        self,
        query: str,
        analysis: Dict[str, Any]
    ) -> List[ClarificationQuestion]:
        """Generate clarifying questions based on analysis."""
        missing = analysis.get("missing_information", [])
        ambiguities = analysis.get("ambiguities", [])
        
        clarification_prompt = f"""Generate clarifying questions to better understand the user's query.

User Question: {query}

Issues Identified:
Missing Information: {', '.join(missing) if missing else 'None'}
Ambiguities: {', '.join(ambiguities) if ambiguities else 'None'}

Generate up to {self.max_clarification_questions} specific, helpful clarifying questions.
Focus on the most important aspects needed to provide an accurate answer.

Respond in JSON format:
{{
    "questions": [
        {{
            "question": "the clarifying question",
            "reason": "why this question is important",
            "category": "scope|specificity|disambiguation|verification"
        }}
    ]
}}"""
        
        try:
            response = await self.llm.generate(
                prompt=clarification_prompt,
                temperature=0.5,
                max_tokens=400
            )
            
            data = self._parse_json_response(response)
            questions = []
            
            for q_data in data.get("questions", [])[:self.max_clarification_questions]:
                questions.append(
                    ClarificationQuestion(
                        question=q_data.get("question", ""),
                        reason=q_data.get("reason", ""),
                        category=q_data.get("category", "specificity")
                    )
                )
            
            return questions
        
        except Exception as e:
            logger.error(f"Failed to generate clarification questions: {e}")
            # Fallback question
            return [
                ClarificationQuestion(
                    question="Could you provide more details about what specific information you're looking for?",
                    reason="Need more context to provide accurate answer",
                    category="specificity"
                )
            ]
    
    async def generate_answer(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        conversation_history: Optional[List[Dict[str, str]]] = None,
        clarifications: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Generate answer using chain-of-thought reasoning.
        
        Args:
            query: User query
            retrieved_docs: Retrieved context documents
            conversation_history: Previous conversation
            clarifications: Answers to clarification questions
            
        Returns:
            Generated answer
        """
        context = self._build_context(retrieved_docs)
        history_context = self._build_history_context(conversation_history)
        clarification_context = self._build_clarification_context(clarifications)
        
        # Build prompt with chain-of-thought
        if self.enable_chain_of_thought:
            system_prompt = """You are an intelligent assistant that thinks step-by-step before answering.
Use the provided context to answer questions accurately.
Always cite sources when possible.
If you're not sure, say so rather than making up information."""
            
            user_prompt = f"""{history_context}

{clarification_context}

Context Information:
{context}

User Question: {query}

Think through this step-by-step:
1. What is the user really asking?
2. What relevant information is in the context?
3. How do the pieces of information connect?
4. What is the most accurate and helpful answer?

Provide a clear, well-structured answer with citations to the source documents."""
        
        else:
            system_prompt = "You are a helpful assistant. Answer based on the provided context."
            user_prompt = f"{context}\n\nQuestion: {query}\n\nAnswer:"
        
        # Generate answer
        answer = await self.llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=800
        )
        
        # Self-verification if enabled
        if self.enable_self_verification:
            answer = await self._verify_answer(query, answer, context)
        
        return answer
    
    async def _verify_answer(
        self,
        query: str,
        answer: str,
        context: str
    ) -> str:
        """Verify the generated answer against the context."""
        verification_prompt = f"""Verify if the following answer is accurate and well-supported by the context.

Context:
{context}

Question: {query}

Answer: {answer}

Is this answer:
1. Factually accurate based on the context?
2. Directly addressing the question?
3. Free from hallucinations or unsupported claims?

If issues are found, provide a corrected answer. If the answer is good, return it as-is.

Respond in JSON format:
{{
    "is_accurate": true|false,
    "issues": ["list of any issues found"],
    "corrected_answer": "improved answer (or original if no issues)"
}}"""
        
        try:
            response = await self.llm.generate(
                prompt=verification_prompt,
                temperature=0.2,
                max_tokens=1000
            )
            
            verification = self._parse_json_response(response)
            
            if not verification.get("is_accurate", True):
                logger.info(f"Answer verification found issues: {verification.get('issues')}")
                return verification.get("corrected_answer", answer)
            
            return answer
        
        except Exception as e:
            logger.error(f"Answer verification failed: {e}")
            return answer
    
    def _build_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved documents."""
        if not retrieved_docs:
            return "No relevant context found."
        
        context_parts = []
        for idx, doc in enumerate(retrieved_docs, 1):
            text = doc.get("text", "")
            source = doc.get("metadata", {}).get("source", "Unknown")
            context_parts.append(f"[Document {idx}] (Source: {source})\n{text}\n")
        
        return "\n".join(context_parts)
    
    def _build_history_context(
        self,
        history: Optional[List[Dict[str, str]]]
    ) -> str:
        """Build context from conversation history."""
        if not history:
            return ""
        
        history_parts = ["Previous Conversation:"]
        for turn in history[-5:]:  # Last 5 turns
            role = turn.get("role", "user")
            content = turn.get("content", "")
            history_parts.append(f"{role.capitalize()}: {content}")
        
        return "\n".join(history_parts) + "\n"
    
    def _build_clarification_context(
        self,
        clarifications: Optional[Dict[str, str]]
    ) -> str:
        """Build context from clarification Q&A."""
        if not clarifications:
            return ""
        
        parts = ["Clarification provided by user:"]
        for question, answer in clarifications.items():
            parts.append(f"Q: {question}\nA: {answer}")
        
        return "\n".join(parts) + "\n"
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling markdown code blocks."""
        # Remove markdown code blocks if present
        response = response.strip()
        if response.startswith("```"):
            # Extract content between code blocks
            lines = response.split("\n")
            response = "\n".join(lines[1:-1])
        
        # Try to find JSON in the response
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from text
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            raise ValueError(f"Could not parse JSON from response: {response}")
