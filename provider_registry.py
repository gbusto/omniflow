from typing import Dict, Type

from omniflow.providers.screenshot import ScreenshotProvider

class ProviderRegistry:
    def __init__(self):
        self._providers: Dict[str, ScreenshotProvider] = {}

    def register(self, provider: ScreenshotProvider):
        if provider.name in self._providers:
            raise ValueError(f"Provider with name {provider.name} already registered.")
        self._providers[provider.name] = provider

    def get(self, name: str) -> ScreenshotProvider:
        provider = self._providers.get(name)
        if not provider:
            raise ValueError(f"Provider with name {name} not found.")
        return provider


provider_registry = ProviderRegistry()

# Register default providers
from omniflow.providers.blender_provider import BlenderProvider
provider_registry.register(BlenderProvider())
