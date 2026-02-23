"""
OpenAI LLM Plugin implementation.
"""

import logging
from typing import List, Optional
import os

from core.plugins.plugin_base import BaseLLMPlugin, PluginCapability, PluginHealth

logger = logging.getLogger(__name__)


class OpenAIPlugin(BaseLLMPlugin):
    """OpenAI GPT implementation."""
    
    async def initialize(self) -> None:
        """Initialize OpenAI client."""
        try:
            from openai import AsyncOpenAI
            
            api_key = self.config.get("openai", {}).get("api_key") or os.getenv("OPENAI_API_KEY")
            self.client = AsyncOpenAI(api_key=api_key)
            self.model = self.config.get("model", "gpt-4o-mini")
            logger.info(f"Initialized OpenAI plugin with model {self.model}")
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """Generate response using OpenAI API."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens or self.config.get("max_tokens", 1000),
            stop=stop_sequences,
            **kwargs
        )
        
        return response.choices[0].message.content
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ):
        """Stream response from OpenAI."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens or self.config.get("max_tokens", 1000),
            stream=True,
            **kwargs
        )
        
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI."""
        response = await self.client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]
    
    async def health_check(self) -> PluginHealth:
        """Check OpenAI API health."""
        try:
            # Simple API call to check connectivity
            await self.client.models.list()
            return PluginHealth(
                status="healthy",
                message="OpenAI API is accessible"
            )
        except Exception as e:
            return PluginHealth(
                status="unhealthy",
                message=f"OpenAI API error: {str(e)}"
            )
    
    def get_capabilities(self) -> PluginCapability:
        """Get OpenAI plugin capabilities."""
        return PluginCapability(
            name="openai",
            supported_features=["text_generation", "streaming", "embeddings"],
            max_input_size=128000,  # GPT-4 Turbo context
            cost_tier="medium",
            latency_tier="low"
        )
