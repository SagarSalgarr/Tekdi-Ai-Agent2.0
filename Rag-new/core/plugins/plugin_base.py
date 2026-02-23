"""
Base plugin interfaces for the intelligent RAG service.

All plugins must inherit from these base classes to ensure consistent behavior
and enable seamless swapping between different provider implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from enum import Enum
from pydantic import BaseModel, Field


class PluginType(str, Enum):
    """Types of plugins supported by the system."""
    LLM = "llm"
    STORAGE = "storage"
    STT = "stt"
    TTS = "tts"
    TRANSLATION = "translation"


class PluginCapability(BaseModel):
    """Describes capabilities of a plugin."""
    name: str
    supported_features: List[str] = Field(default_factory=list)
    max_input_size: Optional[int] = None
    supported_languages: Optional[List[str]] = None
    cost_tier: Optional[str] = None  # low, medium, high
    latency_tier: Optional[str] = None  # low, medium, high


class PluginHealth(BaseModel):
    """Health status of a plugin."""
    status: str  # healthy, degraded, unhealthy
    message: Optional[str] = None
    last_check: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class BasePlugin(ABC):
    """Base class for all plugins."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the plugin with configuration.
        
        Args:
            config: Plugin-specific configuration dictionary
        """
        self.config = config
        self.name = config.get("name", self.__class__.__name__)
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the plugin. Called once on plugin load."""
        pass
    
    @abstractmethod
    async def health_check(self) -> PluginHealth:
        """
        Check if the plugin is healthy and operational.
        
        Returns:
            PluginHealth object with status information
        """
        pass
    
    @abstractmethod
    def get_capabilities(self) -> PluginCapability:
        """
        Get the capabilities of this plugin.
        
        Returns:
            PluginCapability object describing what this plugin can do
        """
        pass
    
    async def cleanup(self) -> None:
        """Cleanup resources. Called on plugin unload."""
        pass


class BaseLLMPlugin(BasePlugin):
    """Base class for LLM provider plugins."""
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Generate text based on the prompt.
        
        Args:
            prompt: User prompt/query
            system_prompt: System instructions for the LLM
            temperature: Sampling temperature (0.0 - 1.0)
            max_tokens: Maximum tokens to generate
            stop_sequences: Sequences that stop generation
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Generated text response
        """
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ):
        """
        Stream generated text in chunks.
        
        Yields:
            Text chunks as they're generated
        """
        pass
    
    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for given texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        pass


class BaseStoragePlugin(BasePlugin):
    """Base class for storage provider plugins."""
    
    @abstractmethod
    async def upload(
        self,
        file_path: str,
        destination: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Upload a file to storage.
        
        Args:
            file_path: Local path to file
            destination: Destination path in storage
            metadata: Optional metadata to attach
            
        Returns:
            URL or identifier of uploaded file
        """
        pass
    
    @abstractmethod
    async def download(self, source: str, destination: str) -> str:
        """
        Download a file from storage.
        
        Args:
            source: Source path/URL in storage
            destination: Local destination path
            
        Returns:
            Local file path
        """
        pass
    
    @abstractmethod
    async def delete(self, path: str) -> bool:
        """
        Delete a file from storage.
        
        Args:
            path: Path to file in storage
            
        Returns:
            True if successful
        """
        pass
    
    @abstractmethod
    async def list_files(
        self,
        path: str,
        recursive: bool = False
    ) -> List[Dict[str, Any]]:
        """
        List files in a storage path.
        
        Args:
            path: Storage path to list
            recursive: Whether to list recursively
            
        Returns:
            List of file information dictionaries
        """
        pass


class BaseSTTPlugin(BasePlugin):
    """Base class for Speech-to-Text provider plugins."""
    
    @abstractmethod
    async def transcribe(
        self,
        audio_file: str,
        language: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Transcribe audio to text.
        
        Args:
            audio_file: Path to audio file
            language: Language code (e.g., 'en', 'hi', 'mr')
            **kwargs: Provider-specific parameters
            
        Returns:
            Transcribed text
        """
        pass
    
    @abstractmethod
    async def transcribe_stream(
        self,
        audio_stream,
        language: Optional[str] = None,
        **kwargs
    ):
        """
        Transcribe streaming audio.
        
        Args:
            audio_stream: Audio data stream
            language: Language code
            
        Yields:
            Transcribed text chunks
        """
        pass


class BaseTTSPlugin(BasePlugin):
    """Base class for Text-to-Speech provider plugins."""
    
    @abstractmethod
    async def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
        voice: Optional[str] = None,
        output_file: Optional[str] = None,
        **kwargs
    ) -> Union[str, bytes]:
        """
        Synthesize text to speech.
        
        Args:
            text: Text to synthesize
            language: Language code
            voice: Voice identifier
            output_file: Optional path to save audio file
            **kwargs: Provider-specific parameters
            
        Returns:
            Audio file path or audio bytes
        """
        pass
    
    @abstractmethod
    async def list_voices(
        self,
        language: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        List available voices.
        
        Args:
            language: Filter by language code
            
        Returns:
            List of voice information dictionaries
        """
        pass


class BaseTranslationPlugin(BasePlugin):
    """Base class for Translation provider plugins."""
    
    @abstractmethod
    async def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
        **kwargs
    ) -> str:
        """
        Translate text from source to target language.
        
        Args:
            text: Text to translate
            source_language: Source language code
            target_language: Target language code
            **kwargs: Provider-specific parameters
            
        Returns:
            Translated text
        """
        pass
    
    @abstractmethod
    async def detect_language(self, text: str) -> str:
        """
        Detect the language of given text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Detected language code
        """
        pass
    
    @abstractmethod
    def get_supported_languages(self) -> List[str]:
        """
        Get list of supported language codes.
        
        Returns:
            List of language codes
        """
        pass
