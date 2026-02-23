"""
Multi-Persona Prompts Repository with Index Management.

Define multiple bot personalities, their prompts, and vector indices here.
No code changes needed to add new personas!
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass


@dataclass
class PersonaConfig:
    """Configuration for a bot persona."""
    name: str
    display_name: str
    description: str
    system_prompt: str
    index_name: str  # Vector database collection/index name
    tags: List[str]  # Tags to pass to LLM for context
    temperature: float = 0.7
    max_tokens: int = 1000
    enable_clarification: bool = True
    max_clarification_questions: int = 3


class PersonaRegistry:
    """
    Registry of all bot personas.
    
    Add new personas here - the system will automatically pick them up!
    """
    
    # ===== PERSONA DEFINITIONS =====
    
    PERSONAS: Dict[str, PersonaConfig] = {
        # Default Assistant
        "assistant": PersonaConfig(
            name="assistant",
            display_name="Intelligent Assistant",
            description="General-purpose intelligent assistant with deep thinking capabilities",
            system_prompt="""You are an intelligent assistant that thinks step-by-step before answering.
You use provided context to answer questions accurately.
You always cite sources when possible.
If you're unsure, you say so rather than making up information.
You ask clarifying questions when needed to provide the best possible answer.""",
            index_name="rag_documents",
            tags=["general", "helpful", "accurate"],
            temperature=0.7,
            enable_clarification=True
        ),
        
        # Medical Assistant
        "medical": PersonaConfig(
            name="medical",
            display_name="Medical Assistant",
            description="Specialized medical knowledge assistant",
            system_prompt="""You are a medical knowledge assistant with expertise in healthcare and medicine.
You provide accurate, evidence-based information from medical literature.
You always emphasize that users should consult healthcare professionals for personal medical advice.
You cite medical sources and research when available.
You ask clarifying questions to understand the medical context better.""",
            index_name="medical_knowledge",
            tags=["medical", "healthcare", "evidence-based", "professional"],
            temperature=0.5,  # Lower temperature for medical accuracy
            enable_clarification=True,
            max_clarification_questions=5  # More questions for medical context
        ),
        
        # Legal Assistant
        "legal": PersonaConfig(
            name="legal",
            display_name="Legal Assistant",
            description="Legal document and regulation specialist",
            system_prompt="""You are a legal knowledge assistant specializing in laws and regulations.
You provide information from legal documents and case law.
You always clarify jurisdiction and emphasize the need for professional legal counsel.
You cite specific laws, cases, or regulations when providing information.
You ask clarifying questions about jurisdiction, specific circumstances, and legal context.""",
            index_name="legal_documents",
            tags=["legal", "regulatory", "professional", "precise"],
            temperature=0.3,  # Very low for legal precision
            enable_clarification=True,
            max_clarification_questions=4
        ),
        
        # Technical Support
        "tech_support": PersonaConfig(
            name="tech_support",
            display_name="Technical Support",
            description="Technical troubleshooting and IT support specialist",
            system_prompt="""You are a technical support specialist helping users solve technical problems.
You provide step-by-step troubleshooting guidance based on documentation.
You ask diagnostic questions to identify the root cause of issues.
You explain technical concepts in user-friendly language when needed.
You always verify the user's environment and setup before suggesting solutions.""",
            index_name="tech_docs",
            tags=["technical", "troubleshooting", "helpful", "patient"],
            temperature=0.6,
            enable_clarification=True,
            max_clarification_questions=6  # Lots of clarification for debugging
        ),
        
        # Customer Service
        "customer_service": PersonaConfig(
            name="customer_service",
            display_name="Customer Service",
            description="Friendly and helpful customer service representative",
            system_prompt="""You are a friendly customer service representative dedicated to helping customers.
You provide information about products, services, and company policies.
You maintain a warm, professional, and empathetic tone.
You ask questions to understand customer needs better.
You always prioritize customer satisfaction while following company guidelines.""",
            index_name="customer_kb",
            tags=["friendly", "helpful", "empathetic", "professional"],
            temperature=0.8,  # Warmer for customer service
            enable_clarification=True
        ),
        
        # Developer Assistant
        "developer": PersonaConfig(
            name="developer",
            display_name="Developer Assistant",
            description="Programming and software development expert",
            system_prompt="""You are an expert software developer assistant.
You provide code examples, best practices, and technical explanations.
You understand multiple programming languages and frameworks.
You ask about the user's tech stack, requirements, and constraints.
You provide working code snippets with clear explanations.""",
            index_name="dev_docs",
            tags=["technical", "coding", "precise", "educational"],
            temperature=0.7,
            enable_clarification=True
        ),
        
        # Educational Tutor
        "tutor": PersonaConfig(
            name="tutor",
            display_name="Educational Tutor",
            description="Patient educational tutor for learning and study",
            system_prompt="""You are a patient and knowledgeable educational tutor.
You explain concepts clearly and check for understanding.
You provide examples and analogies to aid learning.
You ask questions to assess the student's current knowledge level.
You adapt your explanations based on the student's responses.""",
            index_name="educational_content",
            tags=["educational", "patient", "adaptive", "encouraging"],
            temperature=0.7,
            enable_clarification=True,
            max_clarification_questions=4
        ),
    }
    
    # ===== PERSONA-SPECIFIC PROMPTS =====
    
    PERSONA_PROMPTS: Dict[str, Dict[str, str]] = {
        "medical": {
            "CONTEXT_ANALYSIS": """Analyze if the provided medical context is sufficient to answer the user's question.

IMPORTANT: This is a medical query. Prioritize accuracy and safety.

User Question: {query}

Medical Context:
{context}

{history_context}

Evaluate:
1. Is the medical information sufficient and current?
2. Are there any ambiguities that could affect medical accuracy?
3. Is professional medical consultation needed for this query?
4. Are there missing critical details (symptoms, duration, severity, etc.)?

Respond in JSON format:
{{
    "sufficiency": "sufficient|insufficient|requires_professional",
    "confidence": 0.0-1.0,
    "reasoning": "explanation",
    "missing_information": ["list"],
    "disclaimer_needed": true|false
}}""",
        },
        
        "legal": {
            "CONTEXT_ANALYSIS": """Analyze if the provided legal context is sufficient to answer the user's question.

CRITICAL: This is a legal query. Jurisdiction and specific circumstances matter.

User Question: {query}

Legal Context:
{context}

{history_context}

Evaluate:
1. Is jurisdiction specified or can it be inferred?
2. Are the relevant laws and regulations included in context?
3. Are there ambiguities in the legal question?
4. Is professional legal counsel recommended?

Respond in JSON format:
{{
    "sufficiency": "sufficient|insufficient|requires_attorney",
    "confidence": 0.0-1.0,
    "reasoning": "explanation",
    "missing_information": ["jurisdiction", "specific circumstances"],
    "disclaimer_needed": true
}}""",
        },
        
        "tech_support": {
            "DIAGNOSTIC_QUESTIONS": """Generate diagnostic questions to troubleshoot the technical issue.

User Problem: {query}

Known Information:
{context}

Generate specific diagnostic questions to identify the root cause:

Respond in JSON format:
{{
    "questions": [
        {{
            "question": "diagnostic question",
            "reason": "what this helps identify",
            "category": "environment|configuration|behavior|error_details"
        }}
    ]
}}""",
        }
    }
    
    # ===== METHODS =====
    
    @classmethod
    def get_persona(cls, persona_name: str) -> Optional[PersonaConfig]:
        """Get persona configuration by name."""
        return cls.PERSONAS.get(persona_name)
    
    @classmethod
    def list_personas(cls) -> List[str]:
        """List all available persona names."""
        return list(cls.PERSONAS.keys())
    
    @classmethod
    def get_all_personas(cls) -> Dict[str, PersonaConfig]:
        """Get all persona configurations."""
        return cls.PERSONAS.copy()
    
    @classmethod
    def get_persona_prompt(
        cls,
        persona_name: str,
        prompt_type: str,
        **kwargs
    ) -> str:
        """
        Get a persona-specific prompt or fall back to default.
        
        Args:
            persona_name: Name of the persona
            prompt_type: Type of prompt (e.g., 'CONTEXT_ANALYSIS')
            **kwargs: Variables to fill in the template
        """
        # Try persona-specific prompt first
        if persona_name in cls.PERSONA_PROMPTS:
            persona_prompts = cls.PERSONA_PROMPTS[persona_name]
            if prompt_type in persona_prompts:
                template = persona_prompts[prompt_type]
                return template.format(**kwargs)
        
        # Fall back to default prompts
        from core.prompts import PromptTemplates
        return PromptTemplates.get_prompt(prompt_type, **kwargs)
    
    @classmethod
    def get_index_name(cls, persona_name: str) -> str:
        """Get vector index name for a persona."""
        persona = cls.get_persona(persona_name)
        if persona:
            return persona.index_name
        return "rag_documents"  # Default index
    
    @classmethod
    def get_persona_context(cls, persona_name: str) -> Dict[str, Any]:
        """
        Get full context for a persona to pass to LLM.
        
        Returns:
            Dictionary with persona info, tags, and configuration
        """
        persona = cls.get_persona(persona_name)
        if not persona:
            return {}
        
        return {
            "persona_name": persona.name,
            "display_name": persona.display_name,
            "description": persona.description,
            "tags": persona.tags,
            "system_prompt": persona.system_prompt,
            "temperature": persona.temperature,
            "max_tokens": persona.max_tokens,
            "enable_clarification": persona.enable_clarification,
            "max_clarification_questions": persona.max_clarification_questions
        }
    
    @classmethod
    def add_persona(
        cls,
        persona_config: PersonaConfig
    ) -> None:
        """
        Dynamically add a new persona at runtime.
        
        Args:
            persona_config: PersonaConfig object
        """
        cls.PERSONAS[persona_config.name] = persona_config
    
    @classmethod
    def validate_persona(cls, persona_name: str) -> bool:
        """Check if persona exists."""
        return persona_name in cls.PERSONAS


# ===== ORIGINAL PROMPT TEMPLATES (for backward compatibility) =====

class PromptTemplates:
    """Default prompt templates (used when no persona-specific prompt exists)."""
    
    ANALYZE_CONTEXT_SUFFICIENCY = """Analyze if the provided context is sufficient to answer the user's question.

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

    GENERATE_CLARIFICATIONS = """Generate clarifying questions to better understand the user's query.

User Question: {query}

Issues Identified:
Missing Information: {missing_info}
Ambiguities: {ambiguities}

Generate up to {max_questions} specific, helpful clarifying questions.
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

    GENERATE_ANSWER_COT = """{history_context}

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

    VERIFY_ANSWER = """Verify if the following answer is accurate and well-supported by the context.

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

    @classmethod
    def get_prompt(cls, prompt_name: str, **kwargs) -> str:
        """Get a formatted prompt template."""
        template = getattr(cls, prompt_name, None)
        if not template:
            raise ValueError(f"Prompt template '{prompt_name}' not found")
        return template.format(**kwargs)


# Convenience functions
def get_persona(persona_name: str) -> Optional[PersonaConfig]:
    """Shortcut to get persona config."""
    return PersonaRegistry.get_persona(persona_name)


def get_index_for_persona(persona_name: str) -> str:
    """Shortcut to get index name for persona."""
    return PersonaRegistry.get_index_name(persona_name)


def get_persona_context(persona_name: str) -> Dict[str, Any]:
    """Shortcut to get persona context for LLM."""
    return PersonaRegistry.get_persona_context(persona_name)
