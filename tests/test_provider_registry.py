"""Tests for provider registry."""

import pytest
from unittest.mock import Mock

from omniflow.provider_registry import ProviderRegistry, ProviderBase


class MockProviderA(ProviderBase):
    def __init__(self):
        super().__init__(alias="mock_a", kind="test", capabilities={"cap1", "cap2"})


class MockProviderB(ProviderBase):
    def __init__(self):
        super().__init__(alias="mock_b", kind="test", capabilities={"cap2", "cap3"})


class MockProviderC(ProviderBase):
    def __init__(self):
        super().__init__(alias="mock_c", kind="other", capabilities={"cap1"})


def test_provider_registry_register_and_get():
    """Test basic registration and retrieval."""
    registry = ProviderRegistry()
    provider_a = MockProviderA()
    
    registry.register(provider_a)
    retrieved = registry.get(kind="test", alias="mock_a")
    
    assert retrieved is provider_a
    assert retrieved.alias == "mock_a"
    assert retrieved.kind == "test"


def test_provider_registry_duplicate_registration_raises():
    """Test that registering duplicate provider raises ValueError."""
    registry = ProviderRegistry()
    provider_a1 = MockProviderA()
    provider_a2 = MockProviderA()
    
    registry.register(provider_a1)
    
    with pytest.raises(ValueError, match="already registered"):
        registry.register(provider_a2)


def test_provider_registry_get_nonexistent_provider_raises():
    """Test that getting nonexistent provider raises ValueError with helpful message."""
    registry = ProviderRegistry()
    
    with pytest.raises(ValueError, match="not found"):
        registry.get(kind="test", alias="nonexistent")


def test_provider_registry_get_shows_available_providers():
    """Test that get error message shows available providers of that kind."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    registry.register(MockProviderB())
    
    with pytest.raises(ValueError, match="Available.*mock_a.*mock_b"):
        registry.get(kind="test", alias="nonexistent")


def test_provider_registry_list_all():
    """Test listing all providers."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    registry.register(MockProviderB())
    registry.register(MockProviderC())
    
    all_providers = registry.list()
    
    assert set(all_providers) == {"mock_a", "mock_b", "mock_c"}


def test_provider_registry_list_by_kind():
    """Test listing providers filtered by kind."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    registry.register(MockProviderB())
    registry.register(MockProviderC())
    
    test_providers = registry.list(kind="test")
    
    assert set(test_providers) == {"mock_a", "mock_b"}


def test_provider_registry_list_by_capability():
    """Test listing providers filtered by capability."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    registry.register(MockProviderB())
    registry.register(MockProviderC())
    
    cap1_providers = registry.list(capability="cap1")
    cap2_providers = registry.list(capability="cap2")
    cap3_providers = registry.list(capability="cap3")
    
    assert set(cap1_providers) == {"mock_a", "mock_c"}
    assert set(cap2_providers) == {"mock_a", "mock_b"}
    assert set(cap3_providers) == {"mock_b"}


def test_provider_registry_list_by_kind_and_capability():
    """Test listing providers filtered by both kind and capability."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    registry.register(MockProviderB())
    registry.register(MockProviderC())
    
    # Only mock_a has kind="test" and cap1
    providers = registry.list(kind="test", capability="cap1")
    assert providers == ["mock_a"]
    
    # mock_a and mock_b have kind="test" and cap2
    providers = registry.list(kind="test", capability="cap2")
    assert set(providers) == {"mock_a", "mock_b"}
    
    # Only mock_c has kind="other" and cap1
    providers = registry.list(kind="other", capability="cap1")
    assert providers == ["mock_c"]


def test_provider_registry_list_empty_filters():
    """Test that list returns empty when no providers match filters."""
    registry = ProviderRegistry()
    registry.register(MockProviderA())
    
    # No providers of kind "nonexistent"
    assert registry.list(kind="nonexistent") == []
    
    # No providers with capability "nonexistent_cap"
    assert registry.list(capability="nonexistent_cap") == []


def test_provider_base_preflight_default_is_noop():
    """Test that default preflight() does nothing."""
    provider = MockProviderA()
    # Should not raise
    provider.preflight()


def test_provider_base_custom_preflight():
    """Test that custom preflight() can raise errors."""
    class StrictProvider(ProviderBase):
        def __init__(self):
            super().__init__(alias="strict", kind="test", capabilities=set())
        
        def preflight(self):
            raise RuntimeError("Missing required dependency")
    
    provider = StrictProvider()
    
    with pytest.raises(RuntimeError, match="Missing required dependency"):
        provider.preflight()

