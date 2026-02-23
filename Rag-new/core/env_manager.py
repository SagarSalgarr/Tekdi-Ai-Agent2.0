"""
Environment manager for agnostic configuration handling.

Manages environment variables, configuration loading, and provider-agnostic settings.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class EnvironmentManager:
    """
    Centralized environment and configuration manager.
    
    Handles:
    - Environment variable loading
    - Configuration file parsing
    - Provider-agnostic settings
    - Dynamic configuration updates
    """
    
    def __init__(self, config_path: str = "config/config.yaml", env_file: str = ".env"):
        """
        Initialize environment manager.
        
        Args:
            config_path: Path to YAML configuration file
            env_file: Path to .env file
        """
        self.config_path = config_path
        self.env_file = env_file
        self._config: Dict[str, Any] = {}
        self._env_vars: Dict[str, str] = {}
        
        # Load environment and configuration
        self._load_environment()
        self._load_config()
    
    def _load_environment(self) -> None:
        """Load environment variables from .env file."""
        if Path(self.env_file).exists():
            load_dotenv(self.env_file)
            logger.info(f"Loaded environment from {self.env_file}")
        else:
            logger.warning(f"Environment file {self.env_file} not found")
        
        # Store relevant env vars
        self._env_vars = {
            "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
            "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),
            "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY", ""),
            "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY", ""),
            "AZURE_OPENAI_KEY": os.getenv("AZURE_OPENAI_KEY", ""),
            "AZURE_OPENAI_ENDPOINT": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
            "AWS_ACCESS_KEY": os.getenv("AWS_ACCESS_KEY", ""),
            "AWS_SECRET_KEY": os.getenv("AWS_SECRET_KEY", ""),
            "REDIS_HOST": os.getenv("REDIS_HOST", "localhost"),
            "REDIS_PORT": os.getenv("REDIS_PORT", "6379"),
        }
    
    def _load_config(self) -> None:
        """Load configuration from YAML file with environment variable substitution."""
        if not Path(self.config_path).exists():
            logger.warning(f"Config file {self.config_path} not found, using defaults")
            self._config = self._get_default_config()
            return
        
        with open(self.config_path, 'r') as f:
            config_str = f.read()
        
        # Replace environment variables ${VAR_NAME}
        import re
        def replace_env(match):
            var_name = match.group(1)
            return os.getenv(var_name, f"${{{var_name}}}")
        
        config_str = re.sub(r'\$\{([^}]+)\}', replace_env, config_str)
        
        self._config = yaml.safe_load(config_str)
        logger.info(f"Loaded configuration from {self.config_path}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "llm": {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "temperature": 0.7,
                "max_tokens": 1000
            },
            "vector_store": {
                "provider": "qdrant",
                "host": "localhost",
                "port": 6333
            },
            "retrieval": {
                "top_k": 5,
                "hybrid_alpha": 0.7
            },
            "intelligence": {
                "max_clarification_questions": 3,
                "enable_self_verification": True
            }
        }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path (e.g., 'llm.provider')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def set(self, key_path: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path
            value: Value to set
        """
        keys = key_path.split('.')
        config = self._config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        config[keys[-1]] = value
    
    def get_provider_config(self, provider_type: str) -> Dict[str, Any]:
        """
        Get configuration for a specific provider type.
        
        Args:
            provider_type: Type of provider (llm, vector_store, storage, etc.)
            
        Returns:
            Provider configuration dictionary
        """
        return self.get(provider_type, {})
    
    def get_active_provider(self, provider_type: str) -> str:
        """
        Get the active provider name for a given type.
        
        Args:
            provider_type: Type of provider
            
        Returns:
            Active provider name
        """
        return self.get(f"{provider_type}.provider", "")
    
    def get_api_key(self, provider: str) -> Optional[str]:
        """
        Get API key for a specific provider.
        
        Args:
            provider: Provider name (openai, gemini, anthropic, etc.)
            
        Returns:
            API key or None
        """
        key_mapping = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "google": "GOOGLE_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "azure": "AZURE_OPENAI_KEY",
        }
        
        env_var = key_mapping.get(provider.lower())
        if env_var:
            return self._env_vars.get(env_var) or os.getenv(env_var)
        
        return None
    
    def validate_provider_config(self, provider_type: str, provider_name: str) -> bool:
        """
        Validate that a provider has the necessary configuration.
        
        Args:
            provider_type: Type of provider
            provider_name: Name of the provider
            
        Returns:
            True if valid, False otherwise
        """
        if provider_type == "llm":
            # Check if API key exists
            api_key = self.get_api_key(provider_name)
            if not api_key:
                logger.warning(f"No API key found for {provider_name}")
                return False
        
        # Add more validation as needed
        return True
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get the complete configuration dictionary."""
        return self._config.copy()
    
    def reload(self) -> None:
        """Reload configuration from files."""
        self._load_environment()
        self._load_config()
        logger.info("Configuration reloaded")
    
    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            path: Optional path to save to (defaults to config_path)
        """
        save_path = path or self.config_path
        
        # Create directory if it doesn't exist
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            yaml.dump(self._config, f, default_flow_style=False)
        
        logger.info(f"Configuration saved to {save_path}")


# Global instance
_env_manager: Optional[EnvironmentManager] = None


def get_env_manager() -> EnvironmentManager:
    """Get the global environment manager instance."""
    global _env_manager
    if _env_manager is None:
        _env_manager = EnvironmentManager()
    return _env_manager


def get_config(key_path: str, default: Any = None) -> Any:
    """Shortcut to get configuration value."""
    return get_env_manager().get(key_path, default)


def get_api_key(provider: str) -> Optional[str]:
    """Shortcut to get API key."""
    return get_env_manager().get_api_key(provider)
