"""
Google Gemini LLM Plugin implementation.
"""

import logging
from typing import List, Optional
import os

from core.plugins.plugin_base import BaseLLMPlugin, PluginCapability, PluginHealth

logger = logging.getLogger(__name__)


class GeminiPlugin(BaseLLMPlugin):
    """Google Gemini API implementation."""
    
    async def initialize(self) -> None:
        """Initialize Gemini client."""
        try:
            import google.generativeai as genai
            
            api_key = (
                self.config.get("gemini", {}).get("api_key") or
                self.config.get("google", {}).get("api_key") or
                os.getenv("GEMINI_API_KEY") or
                os.getenv("GOOGLE_API_KEY")
            )
            
            if not api_key:
                raise ValueError("No Gemini API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY")
            
            genai.configure(api_key=api_key)
            
            self.model_name = self.config.get("model", "gemini-pro")
            self.model = genai.GenerativeModel(self.model_name)
            
            logger.info(f"Initialized Gemini plugin with model {self.model_name}")
        
        except ImportError:
            raise ImportError(
                "google-generativeai package not installed. "
                "Install with: pip install google-generativeai"
            )
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """Generate response using Gemini API."""
        # Combine system prompt and user prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        # Configure generation
        generation_config = {
            "temperature": temperature,
        }
        
        if max_tokens:
            generation_config["max_output_tokens"] = max_tokens
        
        if stop_sequences:
            generation_config["stop_sequences"] = stop_sequences
        
        # Generate response
        response = await self._generate_async(full_prompt, generation_config)
        
        return response.text
    
    async def _generate_async(self, prompt: str, config: dict):
        """Async wrapper for Gemini generation."""
        import asyncio
        
        # Gemini SDK doesn't have native async, so we use thread pool
        return await asyncio.to_thread(
            self.model.generate_content,
            prompt,
            generation_config=config
        )
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ):
        """Stream response from Gemini."""
        import asyncio
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        generation_config = {
            "temperature": temperature,
        }
        
        if max_tokens:
            generation_config["max_output_tokens"] = max_tokens
        
        # Gemini streaming in async wrapper
        def _stream():
            response = self.model.generate_content(
                full_prompt,
                generation_config=generation_config,
                stream=True
            )
            return response
        
        stream = await asyncio.to_thread(_stream)
        
        for chunk in stream:
            if chunk.text:
                yield chunk.text
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings using Gemini.
        
        Note: Gemini uses a separate embedding model.
        """
        import google.generativeai as genai
        import asyncio
        
        async def _embed_single(text: str):
            result = await asyncio.to_thread(
                genai.embed_content,
                model="models/embedding-001",
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        
        # Embed all texts
        embeddings = []
        for text in texts:
            embedding = await _embed_single(text)
            embeddings.append(embedding)
        
        return embeddings
    
    async def health_check(self) -> PluginHealth:
        """Check Gemini API health."""
        try:
            # Simple generation to check connectivity
            test_response = await self._generate_async(
                "Say 'OK'",
                {"temperature": 0, "max_output_tokens": 10}
            )
            
            if test_response.text:
                return PluginHealth(
                    status="healthy",
                    message="Gemini API is accessible"
                )
            else:
                return PluginHealth(
                    status="degraded",
                    message="Gemini API responding but may have issues"
                )
        
        except Exception as e:
            return PluginHealth(
                status="unhealthy",
                message=f"Gemini API error: {str(e)}"
            )
    
    def get_capabilities(self) -> PluginCapability:
        """Get Gemini plugin capabilities."""
        return PluginCapability(
            name="gemini",
            supported_features=["text_generation", "streaming", "embeddings"],
            max_input_size=30720,  # Gemini Pro context window (tokens)
            cost_tier="low",  # Free tier available
            latency_tier="medium"
        )
