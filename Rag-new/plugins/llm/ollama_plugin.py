"""
Ollama LLM Plugin for local models.
"""

import logging
from typing import List, Optional
import httpx

from core.plugins.plugin_base import BaseLLMPlugin, PluginCapability, PluginHealth

logger = logging.getLogger(__name__)


class OllamaPlugin(BaseLLMPlugin):
    """Ollama local LLM implementation."""
    
    async def initialize(self) -> None:
        """Initialize Ollama client."""
        self.base_url = self.config.get("ollama", {}).get("base_url", "http://localhost:11434")
        self.model = self.config.get("ollama", {}).get("model", "llama3")
        self.client = httpx.AsyncClient(timeout=60.0)
        logger.info(f"Initialized Ollama plugin with model {self.model}")
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """Generate response using Ollama."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        response = await self.client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "temperature": temperature,
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json()["response"]
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ):
        """Stream response from Ollama."""
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        async with self.client.stream(
            "POST",
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "temperature": temperature,
                "stream": True
            }
        ) as response:
            async for line in response.aiter_lines():
                if line:
                    import json
                    data = json.loads(line)
                    if "response" in data:
                        yield data["response"]
    
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings - Ollama doesn't support this natively."""
        raise NotImplementedError("Ollama plugin doesn't support embeddings")
    
    async def health_check(self) -> PluginHealth:
        """Check Ollama health."""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return PluginHealth(
                status="healthy",
                message=f"Ollama is running at {self.base_url}"
            )
        except Exception as e:
            return PluginHealth(
                status="unhealthy",
                message=f"Ollama not accessible: {str(e)}"
            )
    
    def get_capabilities(self) -> PluginCapability:
        """Get Ollama plugin capabilities."""
        return PluginCapability(
            name="ollama",
            supported_features=["text_generation", "streaming"],
            max_input_size=4096,
            cost_tier="low",  # Free, local
            latency_tier="medium"  # Depends on hardware
        )
    
    async def cleanup(self) -> None:
        """Cleanup HTTP client."""
        await self.client.aclose()
