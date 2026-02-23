"""Core plugins package."""

from core.plugins.plugin_base import (
    BasePlugin,
    BaseLLMPlugin,
    BaseStoragePlugin,
    BaseSTTPlugin,
    BaseTTSPlugin,
    BaseTranslationPlugin,
    PluginType,
    PluginCapability,
    PluginHealth,
)
from core.plugins.plugin_manager import PluginManager, PluginRegistry

__all__ = [
    "BasePlugin",
    "BaseLLMPlugin",
    "BaseStoragePlugin",
    "BaseSTTPlugin",
    "BaseTTSPlugin",
    "BaseTranslationPlugin",
    "PluginType",
    "PluginCapability",
    "PluginHealth",
    "PluginManager",
    "PluginRegistry",
]
