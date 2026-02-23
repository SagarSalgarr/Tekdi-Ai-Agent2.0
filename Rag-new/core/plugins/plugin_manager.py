"""
Plugin manager for loading, registering, and routing to different provider plugins.

This module handles dynamic plugin discovery, initialization, fallback logic,
and intelligent routing based on task requirements.
"""

import importlib
import logging
from typing import Any, Dict, List, Optional, Type
from pathlib import Path
import asyncio

from core.plugins.plugin_base import (
    BasePlugin,
    BaseLLMPlugin,
    BaseStoragePlugin,
    BaseSTTPlugin,
    BaseTTSPlugin,
    BaseTranslationPlugin,
    PluginType,
    PluginHealth
)

logger = logging.getLogger(__name__)


class PluginRegistry:
    """Registry for managing available plugins."""
    
    def __init__(self):
        self._plugins: Dict[PluginType, Dict[str, Type[BasePlugin]]] = {
            PluginType.LLM: {},
            PluginType.STORAGE: {},
            PluginType.STT: {},
            PluginType.TTS: {},
            PluginType.TRANSLATION: {},
        }
        self._instances: Dict[str, BasePlugin] = {}
    
    def register(
        self,
        plugin_type: PluginType,
        name: str,
        plugin_class: Type[BasePlugin]
    ):
        """Register a plugin class."""
        self._plugins[plugin_type][name] = plugin_class
        logger.info(f"Registered {plugin_type.value} plugin: {name}")
    
    def get_plugin_class(
        self,
        plugin_type: PluginType,
        name: str
    ) -> Optional[Type[BasePlugin]]:
        """Get a registered plugin class."""
        return self._plugins[plugin_type].get(name)
    
    def list_plugins(self, plugin_type: PluginType) -> List[str]:
        """List all registered plugins of a given type."""
        return list(self._plugins[plugin_type].keys())
    
    def register_instance(self, name: str, instance: BasePlugin):
        """Register an initialized plugin instance."""
        self._instances[name] = instance
    
    def get_instance(self, name: str) -> Optional[BasePlugin]:
        """Get a plugin instance."""
        return self._instances.get(name)


class PluginManager:
    """
    Manages plugin lifecycle, routing, and fallback logic.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize plugin manager.
        
        Args:
            config: Configuration dictionary with plugin settings
        """
        self.config = config
        self.registry = PluginRegistry()
        self._initialized = False
        
        # Plugin routing configuration
        self.primary_plugins: Dict[PluginType, str] = {}
        self.fallback_plugins: Dict[PluginType, List[str]] = {}
    
    async def initialize(self) -> None:
        """Initialize the plugin manager and load all configured plugins."""
        if self._initialized:
            return
        
        logger.info("Initializing Plugin Manager...")
        
        # Discover and register plugins
        await self._discover_plugins()
        
        # Load configured plugins
        await self._load_configured_plugins()
        
        self._initialized = True
        logger.info("Plugin Manager initialized successfully")
    
    async def _discover_plugins(self) -> None:
        """Discover available plugins by scanning plugin directories."""
        plugin_dirs = {
            PluginType.LLM: "plugins/llm",
            PluginType.STORAGE: "plugins/storage",
            PluginType.STT: "plugins/stt",
            PluginType.TTS: "plugins/tts",
            PluginType.TRANSLATION: "plugins/translation",
        }
        
        for plugin_type, plugin_dir in plugin_dirs.items():
            dir_path = Path(plugin_dir)
            if not dir_path.exists():
                continue
            
            for plugin_file in dir_path.glob("*_plugin.py"):
                try:
                    # Import the plugin module
                    module_name = f"{plugin_dir.replace('/', '.')}.{plugin_file.stem}"
                    module = importlib.import_module(module_name)
                    
                    # Find plugin classes in the module
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (isinstance(attr, type) and 
                            issubclass(attr, BasePlugin) and 
                            attr is not BasePlugin):
                            
                            plugin_name = plugin_file.stem.replace("_plugin", "")
                            self.registry.register(plugin_type, plugin_name, attr)
                
                except Exception as e:
                    logger.error(f"Failed to discover plugin {plugin_file}: {e}")
    
    async def _load_configured_plugins(self) -> None:
        """Load and initialize plugins based on configuration."""
        
        # Load LLM plugins
        if "llm" in self.config:
            await self._load_plugin_type(
                PluginType.LLM,
                self.config["llm"]
            )
        
        # Load Storage plugins
        if "storage" in self.config:
            await self._load_plugin_type(
                PluginType.STORAGE,
                self.config["storage"]
            )
        
        # Load STT plugins
        if "stt" in self.config:
            await self._load_plugin_type(
                PluginType.STT,
                self.config["stt"]
            )
        
        # Load TTS plugins
        if "tts" in self.config:
            await self._load_plugin_type(
                PluginType.TTS,
                self.config["tts"]
            )
        
        # Load Translation plugins
        if "translation" in self.config:
            await self._load_plugin_type(
                PluginType.TRANSLATION,
                self.config["translation"]
            )
    
    async def _load_plugin_type(
        self,
        plugin_type: PluginType,
        config: Dict[str, Any]
    ) -> None:
        """Load plugins of a specific type."""
        primary = config.get("provider")
        fallbacks = config.get("fallbacks", [])
        
        if primary:
            await self._load_plugin(plugin_type, primary, config)
            self.primary_plugins[plugin_type] = primary
        
        for fallback in fallbacks:
            await self._load_plugin(plugin_type, fallback, config)
        
        self.fallback_plugins[plugin_type] = fallbacks
    
    async def _load_plugin(
        self,
        plugin_type: PluginType,
        name: str,
        config: Dict[str, Any]
    ) -> None:
        """Load and initialize a single plugin."""
        try:
            plugin_class = self.registry.get_plugin_class(plugin_type, name)
            if not plugin_class:
                logger.warning(f"Plugin {name} not found for type {plugin_type}")
                return
            
            # Create instance
            instance = plugin_class(config)
            
            # Initialize
            await instance.initialize()
            
            # Register instance
            instance_name = f"{plugin_type.value}_{name}"
            self.registry.register_instance(instance_name, instance)
            
            logger.info(f"Loaded {plugin_type.value} plugin: {name}")
        
        except Exception as e:
            logger.error(f"Failed to load plugin {name}: {e}")
    
    async def get_plugin(
        self,
        plugin_type: PluginType,
        preferred: Optional[str] = None
    ) -> Optional[BasePlugin]:
        """
        Get a plugin instance with fallback support.
        
        Args:
            plugin_type: Type of plugin to get
            preferred: Preferred plugin name (overrides primary)
            
        Returns:
            Plugin instance or None if unavailable
        """
        # Determine plugin name to try
        if preferred:
            candidates = [preferred]
        else:
            primary = self.primary_plugins.get(plugin_type)
            fallbacks = self.fallback_plugins.get(plugin_type, [])
            candidates = [primary] + fallbacks if primary else fallbacks
        
        # Try each candidate
        for name in candidates:
            if not name:
                continue
            
            instance_name = f"{plugin_type.value}_{name}"
            instance = self.registry.get_instance(instance_name)
            
            if instance:
                # Check health
                try:
                    health = await asyncio.wait_for(
                        instance.health_check(),
                        timeout=5.0
                    )
                    if health.status == "healthy":
                        return instance
                    else:
                        logger.warning(
                            f"Plugin {name} is {health.status}: {health.message}"
                        )
                except asyncio.TimeoutError:
                    logger.warning(f"Plugin {name} health check timed out")
                except Exception as e:
                    logger.error(f"Plugin {name} health check failed: {e}")
        
        logger.error(f"No healthy {plugin_type.value} plugin available")
        return None
    
    async def route_plugin(
        self,
        plugin_type: PluginType,
        task_requirements: Optional[Dict[str, Any]] = None
    ) -> Optional[BasePlugin]:
        """
        Intelligently route to the best plugin based on task requirements.
        
        Args:
            plugin_type: Type of plugin needed
            task_requirements: Dict with requirements like:
                - cost_tier: low|medium|high
                - latency_tier: low|medium|high  
                - features: List of required features
                - language: Required language support
            
        Returns:
            Best matching plugin instance
        """
        if not task_requirements:
            return await self.get_plugin(plugin_type)
        
        # Get all candidate plugins
        primary = self.primary_plugins.get(plugin_type)
        fallbacks = self.fallback_plugins.get(plugin_type, [])
        candidates = ([primary] + fallbacks) if primary else fallbacks
        
        # Score each candidate
        best_plugin = None
        best_score = -1
        
        for name in candidates:
            if not name:
                continue
            
            instance_name = f"{plugin_type.value}_{name}"
            instance = self.registry.get_instance(instance_name)
            
            if not instance:
                continue
            
            # Check health first
            try:
                health = await instance.health_check()
                if health.status != "healthy":
                    continue
            except:
                continue
            
            # Score based on capabilities
            score = self._score_plugin(instance, task_requirements)
            
            if score > best_score:
                best_score = score
                best_plugin = instance
        
        return best_plugin
    
    def _score_plugin(
        self,
        plugin: BasePlugin,
        requirements: Dict[str, Any]
    ) -> float:
        """Score a plugin against task requirements."""
        capabilities = plugin.get_capabilities()
        score = 0.0
        
        # Cost tier match
        if "cost_tier" in requirements:
            if capabilities.cost_tier == requirements["cost_tier"]:
                score += 10
        
        # Latency tier match
        if "latency_tier" in requirements:
            if capabilities.latency_tier == requirements["latency_tier"]:
                score += 10
        
        # Feature support
        if "features" in requirements:
            required_features = set(requirements["features"])
            supported_features = set(capabilities.supported_features)
            if required_features.issubset(supported_features):
                score += 20
            else:
                # Partial match
                overlap = required_features & supported_features
                score += (len(overlap) / len(required_features)) * 20
        
        # Language support
        if "language" in requirements and capabilities.supported_languages:
            if requirements["language"] in capabilities.supported_languages:
                score += 10
        
        return score
    
    async def cleanup(self) -> None:
        """Cleanup all plugin instances."""
        for instance in self.registry._instances.values():
            try:
                await instance.cleanup()
            except Exception as e:
                logger.error(f"Error cleaning up plugin: {e}")
