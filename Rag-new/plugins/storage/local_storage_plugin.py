"""
Local filesystem storage plugin.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import shutil
import os

from core.plugins.plugin_base import BaseStoragePlugin, PluginCapability, PluginHealth

logger = logging.getLogger(__name__)


class LocalStoragePlugin(BaseStoragePlugin):
    """Local filesystem storage implementation."""
    
    async def initialize(self) -> None:
        """Initialize local storage."""
        self.base_path = Path(self.config.get("local", {}).get("base_path", "./data/documents"))
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized local storage at {self.base_path}")
    
    async def upload(
        self,
        file_path: str,
        destination: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Upload file to local storage."""
        dest_path = self.base_path / destination
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        shutil.copy2(file_path, dest_path)
        return str(dest_path)
    
    async def download(self, source: str, destination: str) -> str:
        """Copy file from local storage."""
        source_path = self.base_path / source
        shutil.copy2(source_path, destination)
        return destination
    
    async def delete(self, path: str) -> bool:
        """Delete file from local storage."""
        file_path = self.base_path / path
        if file_path.exists():
            file_path.unlink()
            return True
        return False
    
    async def list_files(
        self,
        path: str,
        recursive: bool = False
    ) -> List[Dict[str, Any]]:
        """List files in local storage."""
        dir_path = self.base_path / path
        
        if not dir_path.exists():
            return []
        
        files = []
        pattern = "**/*" if recursive else "*"
        
        for file_path in dir_path.glob(pattern):
            if file_path.is_file():
                files.append({
                    "path": str(file_path.relative_to(self.base_path)),
                    "size": file_path.stat().st_size,
                    "modified": file_path.stat().st_mtime
                })
        
        return files
    
    async def health_check(self) -> PluginHealth:
        """Check storage health."""
        if self.base_path.exists() and os.access(self.base_path, os.W_OK):
            return PluginHealth(
                status="healthy",
                message=f"Local storage accessible at {self.base_path}"
            )
        return PluginHealth(
            status="unhealthy",
            message="Local storage path not accessible"
        )
    
    def get_capabilities(self) -> PluginCapability:
        """Get local storage capabilities."""
        return PluginCapability(
            name="local_storage",
            supported_features=["upload", "download", "delete", "list"],
            cost_tier="low",
            latency_tier="low"
        )
