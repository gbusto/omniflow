"""Tests for LabelVisionToText step with mocked providers."""

import pytest
from unittest.mock import Mock, patch
from PIL import Image

from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.labeling import (
    LabelVisionToText,
    LabelVisionToTextStableDiffusion,
    LabelVisionToTextSDXL,
    LABEL_PROFILES,
)
from omniflow.step import StepType


@pytest.fixture
def sample_image():
    """Create a simple test image."""
    return Image.new("RGB", (64, 64), color=(255, 0, 0))


@pytest.fixture
def mock_caption_provider():
    """Mock a caption provider."""
    mock_provider = Mock()
    mock_provider.alias = "mock"
    mock_provider.kind = "model"
    mock_provider.capabilities = {"caption"}
    mock_provider.preflight = Mock(return_value=None)
    mock_provider.caption = Mock(return_value="A red square test image with solid color background")
    return mock_provider


@pytest.fixture
def mock_provider_registry(mock_caption_provider):
    """Mock the provider registry to return our mock provider."""
    with patch("omniflow.steps.labeling.provider_registry") as mock_registry:
        mock_registry.get = Mock(return_value=mock_caption_provider)
        mock_registry.list = Mock(return_value=["mock", "gemini", "openai"])
        yield mock_registry


def test_label_vision_to_text_uses_label_step_type():
    """Verify that LabelVisionToText uses StepType.LABEL."""
    step = LabelVisionToText(provider="gemini", model="gemini-2.5-flash-lite")
    assert step.type == StepType.LABEL


def test_label_vision_to_text_adds_caption_to_metadata(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that caption is added to metadata correctly."""
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl")
    result = list(step(ds).samples)
    
    assert len(result) == 1
    assert "labels" in result[0].metadata
    assert "caption" in result[0].metadata["labels"]
    assert isinstance(result[0].metadata["labels"]["caption"], str)
    assert len(result[0].metadata["labels"]["caption"]) > 0
    
    # Verify provider.caption was called
    mock_caption_provider.caption.assert_called_once()


def test_label_vision_to_text_respects_overwrite_false(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that existing captions are not overwritten when overwrite=False."""
    existing_caption = "Existing caption should not change"
    sample = Sample(
        id="test1",
        modality=Modality.IMAGE,
        content=sample_image,
        metadata={"labels": {"caption": existing_caption}}
    )
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", overwrite=False)
    result = list(step(ds).samples)
    
    # Caption should be unchanged
    assert result[0].metadata["labels"]["caption"] == existing_caption
    # Provider should not have been called
    mock_caption_provider.caption.assert_not_called()


def test_label_vision_to_text_overwrites_when_overwrite_true(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that existing captions are overwritten when overwrite=True."""
    existing_caption = "Old caption"
    sample = Sample(
        id="test1",
        modality=Modality.IMAGE,
        content=sample_image,
        metadata={"labels": {"caption": existing_caption}}
    )
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", overwrite=True)
    result = list(step(ds).samples)
    
    # Caption should be new
    assert result[0].metadata["labels"]["caption"] != existing_caption
    # Provider should have been called
    mock_caption_provider.caption.assert_called()


def test_label_vision_to_text_respects_max_chars(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that max_chars limit is enforced."""
    # Mock a very long caption
    long_caption = "A" * 500
    mock_caption_provider.caption.return_value = long_caption
    
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", max_chars_override=50)
    result = list(step(ds).samples)
    
    caption = result[0].metadata["labels"]["caption"]
    assert len(caption) <= 50


def test_label_vision_to_text_respects_max_tokens(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that max_tokens limit is enforced via whitespace tokenization."""
    # Mock a caption with many words
    words_caption = " ".join([f"word{i}" for i in range(100)])
    mock_caption_provider.caption.return_value = words_caption
    
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", max_tokens=10)
    result = list(step(ds).samples)
    
    caption = result[0].metadata["labels"]["caption"]
    word_count = len(caption.split())
    assert word_count <= 10


def test_label_vision_to_text_stores_provenance(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that provenance information is stored in metadata."""
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl")
    result = list(step(ds).samples)
    
    assert "provenance" in result[0].metadata
    provenance = result[0].metadata["provenance"]
    assert len(provenance) > 0
    
    # Find the labeling step provenance
    label_prov = [p for p in provenance if "label" in p.get("step", "")]
    assert len(label_prov) > 0
    assert "provider" in label_prov[0]
    assert label_prov[0]["provider"] == "mock"
    assert "model" in label_prov[0]
    assert "profile" in label_prov[0]


def test_label_vision_to_text_profile_alias_stable_diffusion_to_sdxl():
    """Test that 'stable_diffusion' profile is aliased to 'sdxl'."""
    step = LabelVisionToText(provider="gemini", model="test", profile="stable_diffusion")
    assert step.profile == "sdxl"


def test_label_vision_to_text_custom_field_path(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that custom field paths work correctly."""
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", field="custom.path.caption")
    result = list(step(ds).samples)
    
    assert "custom" in result[0].metadata
    assert "path" in result[0].metadata["custom"]
    assert "caption" in result[0].metadata["custom"]["path"]


def test_label_vision_to_text_custom_prompt_passed_to_provider(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that custom_prompt is passed to provider."""
    custom_prompt = "Describe this image in one word"
    
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", custom_prompt=custom_prompt)
    result = list(step(ds).samples)
    
    # Verify provider.caption was called with custom_prompt in guidance
    mock_caption_provider.caption.assert_called_once()
    call_kwargs = mock_caption_provider.caption.call_args[1]
    assert "guidance" in call_kwargs
    assert custom_prompt in call_kwargs["guidance"]


def test_label_vision_to_text_context_hint_added_to_guidance(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that context_hint is added to guidance."""
    context_hint = "3D render"
    
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl", context_hint=context_hint)
    result = list(step(ds).samples)
    
    # Verify provider.caption was called with context_hint in guidance
    mock_caption_provider.caption.assert_called_once()
    call_kwargs = mock_caption_provider.caption.call_args[1]
    assert "guidance" in call_kwargs
    assert context_hint in call_kwargs["guidance"]


def test_label_vision_to_text_errors_logged_to_metadata(
    sample_image, mock_provider_registry, mock_caption_provider
):
    """Test that provider errors are logged to metadata without halting pipeline."""
    # Make provider raise an error
    mock_caption_provider.caption.side_effect = RuntimeError("API error")
    
    sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
    ds = Dataset(samples=iter([sample]))
    
    step = LabelVisionToText(provider="mock", model="test-model", profile="sdxl")
    result = list(step(ds).samples)
    
    # Sample should still be yielded
    assert len(result) == 1
    # Error should be in metadata
    assert "errors" in result[0].metadata
    assert len(result[0].metadata["errors"]) > 0
    assert "API error" in result[0].metadata["errors"][0]["error"]


def test_label_vision_to_text_stable_diffusion_preset():
    """Test that LabelVisionToTextStableDiffusion uses correct profile."""
    step = LabelVisionToTextStableDiffusion(provider="gemini", model="test-model")
    assert step.profile == "sdxl"
    assert step.field == "labels.caption"


def test_label_vision_to_text_sdxl_preset():
    """Test that LabelVisionToTextSDXL uses correct profile."""
    step = LabelVisionToTextSDXL(provider="openai", model="gpt-4o-mini")
    assert step.profile == "sdxl"
    assert step.field == "labels.caption"


def test_label_vision_to_text_preflight_calls_provider_preflight(
    mock_provider_registry, mock_caption_provider
):
    """Test that preflight() calls provider.preflight()."""
    step = LabelVisionToText(provider="mock", model="test-model")
    step.preflight()
    
    # Verify registry.get and provider.preflight were called
    mock_provider_registry.get.assert_called_with(kind="model", alias="mock")
    mock_caption_provider.preflight.assert_called_once()


def test_label_vision_to_text_preflight_raises_on_provider_failure(
    mock_provider_registry, mock_caption_provider
):
    """Test that preflight() raises when provider preflight fails."""
    # Make provider.preflight raise
    mock_caption_provider.preflight.side_effect = RuntimeError("Missing API key")
    
    step = LabelVisionToText(provider="mock", model="test-model")
    
    with pytest.raises(RuntimeError, match="preflight"):
        step.preflight()
