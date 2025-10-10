"""Provider registry and base classes for unified provider system.

Provides:
- ProviderBase: Base class for all providers with preflight validation
- Capability protocols: ProviderCaption, ProviderMeshRender
- ProviderRegistry: Central registry with kind/capability filtering
"""

from typing import Dict, List, Optional, Protocol, Set, Tuple, Any
from abc import ABC, abstractmethod


# ============================================================================
# Base Provider
# ============================================================================

class ProviderBase(ABC):
    """Base class for all Omniflow providers.
    
    Providers implement specific capabilities (e.g., caption, render) and
    can declare their kind and capabilities for registry filtering.
    
    Attributes:
        alias: Short name for registry lookup (e.g., "blender", "gemini")
        kind: Provider category (e.g., "mesh_render", "model")
        capabilities: Set of capabilities this provider offers (e.g., {"render"})
    """
    
    def __init__(self, alias: str, kind: str, capabilities: Set[str]):
        self.alias = alias
        self.kind = kind
        self.capabilities = capabilities
    
    def preflight(self) -> None:
        """Validate that provider can run (check env vars, dependencies, etc.).
        
        Raises:
            RuntimeError: If provider cannot run (missing dependencies, env vars, etc.)
        """
        pass  # Default: no checks


# ============================================================================
# Capability Protocols
# ============================================================================

class ProviderCaption(Protocol):
    """Protocol for providers that can generate image captions."""
    
    def caption(self, image: Any, model: str, guidance: str, max_tokens: Optional[int] = None) -> str:
        """Generate a caption for an image.
        
        Args:
            image: PIL Image to caption
            model: Model identifier (e.g., "gemini-2.5-flash-lite")
            guidance: Guidance/system prompt for caption generation
            max_tokens: Optional token limit
            
        Returns:
            Generated caption text
        """
        ...


class ProviderMeshRender(Protocol):
    """Protocol for providers that can render 3D meshes."""
    
    def render(
        self,
        mesh: Any,
        views: List[Tuple[float, float]],
        fov_degrees: float,
        size_px: int,
        bg: Optional[str],
        verbose: bool = False
    ) -> List[Tuple[str, Any]]:
        """Render a 3D mesh from multiple viewpoints.
        
        Args:
            mesh: Mesh to render (path or object)
            views: List of (elevation, azimuth) tuples in degrees
            fov_degrees: Camera field of view in degrees
            size_px: Output image size in pixels
            bg: Background color (hex) or None for transparent
            verbose: Whether to print debug info
            
        Returns:
            List of (image_id, PIL.Image) tuples
        """
        ...


# ============================================================================
# Provider Registry
# ============================================================================

class ProviderRegistry:
    """Central registry for providers with kind and capability filtering."""
    
    def __init__(self):
        # Store providers by (kind, alias) for fast lookup
        self._providers: Dict[Tuple[str, str], ProviderBase] = {}
        # Index by kind for listing
        self._by_kind: Dict[str, List[str]] = {}
    
    def register(self, provider: ProviderBase):
        """Register a provider.
        
        Args:
            provider: Provider instance to register
            
        Raises:
            ValueError: If provider with same (kind, alias) already registered
        """
        key = (provider.kind, provider.alias)
        if key in self._providers:
            raise ValueError(
                f"Provider '{provider.alias}' of kind '{provider.kind}' already registered"
            )
        
        self._providers[key] = provider
        self._by_kind.setdefault(provider.kind, []).append(provider.alias)
    
    def get(self, kind: str, alias: str) -> ProviderBase:
        """Get a provider by kind and alias.
        
        Args:
            kind: Provider kind (e.g., "model", "mesh_render")
            alias: Provider alias (e.g., "gemini", "blender")
            
        Returns:
            Provider instance
            
        Raises:
            ValueError: If provider not found
        """
        key = (kind, alias)
        provider = self._providers.get(key)
        if not provider:
            available = self.list(kind=kind)
            raise ValueError(
                f"Provider '{alias}' of kind '{kind}' not found. "
                f"Available for kind '{kind}': {available}"
            )
        return provider
    
    def list(self, kind: Optional[str] = None, capability: Optional[str] = None) -> List[str]:
        """List provider aliases matching filters.
        
        Args:
            kind: Optional kind filter (e.g., "model")
            capability: Optional capability filter (e.g., "caption")
            
        Returns:
            List of provider aliases matching filters
        """
        candidates = []
        
        if kind is not None:
            # Filter by kind
            for (k, alias), provider in self._providers.items():
                if k == kind:
                    if capability is None or capability in provider.capabilities:
                        candidates.append(alias)
        else:
            # All providers
            for (k, alias), provider in self._providers.items():
                if capability is None or capability in provider.capabilities:
                    candidates.append(alias)
        
        return sorted(set(candidates))

    def providers_for(self, kind: Optional[str] = None, capability: Optional[str] = None) -> List[str]:
        """Convenience wrapper to list providers by kind/capability.

        This is equivalent to calling `list(kind=..., capability=...)` and is
        provided for readability in user code and docs.

        Args:
            kind: Optional kind filter (e.g., "model", "mesh_render")
            capability: Optional capability filter (e.g., "caption", "render")

        Returns:
            List of provider aliases that match the filters.
        """
        return self.list(kind=kind, capability=capability)


# Global registry instance
provider_registry = ProviderRegistry()


# ============================================================================
# Register default providers
# ============================================================================

# Import and register providers
from omniflow.providers.mesh_providers import ProviderBlender
from omniflow.providers.model_providers import ProviderGemini, ProviderOpenAI

provider_registry.register(ProviderBlender())
provider_registry.register(ProviderGemini())
provider_registry.register(ProviderOpenAI())
