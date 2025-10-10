"""Tests for LabelVisionToText step with mocked DSPy calls."""

import pytest
from unittest.mock import Mock, patch, MagicMock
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
def mock_dspy_response():
    """Mock DSPy captioner response."""
    mock_result = Mock()
    mock_result.caption = "A red square test image with solid color background"
    return mock_result


@pytest.fixture
def mock_dspy_captioner(mock_dspy_response):
    """Mock the DSPy ChainOfThought captioner."""
    with patch("omniflow.steps.labeling.dspy.ChainOfThought") as mock_cot:
        mock_captioner_instance = Mock()
        mock_captioner_instance.return_value = mock_dspy_response
        mock_cot.return_value = mock_captioner_instance
        yield mock_captioner_instance


@pytest.fixture
def mock_dspy_lm():
    """Mock the DSPy LM."""
    with patch("omniflow.steps.labeling.dspy.LM") as mock_lm_class:
        mock_lm_instance = Mock()
        mock_lm_class.return_value = mock_lm_instance
        yield mock_lm_instance


@pytest.fixture
def mock_dspy_context():
    """Mock dspy.context as a context manager."""
    with patch("omniflow.steps.labeling.dspy.context") as mock_ctx:
        mock_ctx.return_value.__enter__ = Mock(return_value=None)
        mock_ctx.return_value.__exit__ = Mock(return_value=None)
        yield mock_ctx


@pytest.fixture
def mock_dspy_image():
    """Mock dspy.Image."""
    with patch("omniflow.steps.labeling.dspy.Image") as mock_img:
        mock_img.return_value = Mock()
        yield mock_img


def test_label_vision_to_text_uses_label_step_type():
    """Verify that LabelVisionToText uses StepType.LABEL."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        step = LabelVisionToText()
        assert step.type == StepType.LABEL


def test_label_vision_to_text_adds_caption_to_metadata(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that caption is added to metadata correctly."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl")
        result = list(step(ds).samples)
        
        assert len(result) == 1
        assert "labels" in result[0].metadata
        assert "caption" in result[0].metadata["labels"]
        assert isinstance(result[0].metadata["labels"]["caption"], str)
        assert len(result[0].metadata["labels"]["caption"]) > 0


def test_label_vision_to_text_respects_overwrite_false(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that existing captions are not overwritten when overwrite=False."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        existing_caption = "Existing caption should not change"
        sample = Sample(
            id="test1",
            modality=Modality.IMAGE,
            content=sample_image,
            metadata={"labels": {"caption": existing_caption}}
        )
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", overwrite=False)
        result = list(step(ds).samples)
        
        # Caption should be unchanged
        assert result[0].metadata["labels"]["caption"] == existing_caption
        # Captioner should not have been called
        mock_dspy_captioner.assert_not_called()


def test_label_vision_to_text_overwrites_when_overwrite_true(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that existing captions are overwritten when overwrite=True."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        existing_caption = "Old caption"
        sample = Sample(
            id="test1",
            modality=Modality.IMAGE,
            content=sample_image,
            metadata={"labels": {"caption": existing_caption}}
        )
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", overwrite=True)
        result = list(step(ds).samples)
        
        # Caption should be new
        assert result[0].metadata["labels"]["caption"] != existing_caption
        # Captioner should have been called
        mock_dspy_captioner.assert_called()


def test_label_vision_to_text_respects_max_chars(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that max_chars limit is enforced."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        # Mock a very long caption
        long_caption = "A" * 500
        mock_response = Mock()
        mock_response.caption = long_caption
        mock_dspy_captioner.return_value = mock_response
        
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", max_chars_override=50)
        result = list(step(ds).samples)
        
        caption = result[0].metadata["labels"]["caption"]
        assert len(caption) <= 50


def test_label_vision_to_text_respects_max_tokens(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that max_tokens limit is enforced via whitespace tokenization."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        # Mock a caption with many words
        words_caption = " ".join([f"word{i}" for i in range(100)])
        mock_response = Mock()
        mock_response.caption = words_caption
        mock_dspy_captioner.return_value = mock_response
        
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", max_tokens=10)
        result = list(step(ds).samples)
        
        caption = result[0].metadata["labels"]["caption"]
        word_count = len(caption.split())
        assert word_count <= 10


def test_label_vision_to_text_stores_provenance(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that provenance information is stored in metadata."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", model="gemini/gemini-2.5-flash-lite")
        result = list(step(ds).samples)
        
        assert "provenance" in result[0].metadata
        provenance = result[0].metadata["provenance"]
        assert len(provenance) > 0
        
        # Find the labeling step provenance
        label_prov = [p for p in provenance if "label" in p.get("step", "")]
        assert len(label_prov) > 0
        assert "model" in label_prov[0]
        assert "profile" in label_prov[0]


def test_label_vision_to_text_profile_alias_stable_diffusion_to_sdxl():
    """Test that 'stable_diffusion' profile is aliased to 'sdxl'."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        step = LabelVisionToText(profile="stable_diffusion")
        assert step.profile == "sdxl"


def test_label_vision_to_text_custom_field_path(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that custom field paths work correctly."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", field="custom.path.caption")
        result = list(step(ds).samples)
        
        assert "custom" in result[0].metadata
        assert "path" in result[0].metadata["custom"]
        assert "caption" in result[0].metadata["custom"]["path"]


def test_label_vision_to_text_custom_prompt_overrides_profile(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that custom_prompt overrides profile guidance."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        custom_prompt = "Describe this image in one word"
        
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl", custom_prompt=custom_prompt)
        result = list(step(ds).samples)
        
        # Verify captioner was called with custom prompt in guidance
        calls = mock_dspy_captioner.call_args_list
        assert len(calls) > 0
        call_kwargs = calls[0][1] if calls[0][1] else calls[0][0]
        # The guidance should contain our custom prompt
        if isinstance(call_kwargs, dict):
            assert custom_prompt in str(call_kwargs.get("guidance", ""))


def test_label_vision_to_text_handles_errors_gracefully(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that errors during captioning are caught and logged."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        # Make the captioner raise an exception
        mock_dspy_captioner.side_effect = Exception("API Error")
        
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl")
        result = list(step(ds).samples)
        
        # Sample should still be yielded
        assert len(result) == 1
        # Error should be in metadata
        assert "errors" in result[0].metadata
        assert len(result[0].metadata["errors"]) > 0
        assert "API Error" in result[0].metadata["errors"][0]["error"]


def test_label_vision_to_text_stable_diffusion_preset(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test the StableDiffusion convenience preset."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToTextStableDiffusion()
        result = list(step(ds).samples)
        
        assert len(result) == 1
        assert "labels" in result[0].metadata
        assert "caption" in result[0].metadata["labels"]
        assert step.profile == "sdxl"  # Should use sdxl profile


def test_label_vision_to_text_sdxl_preset(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test the SDXL convenience preset."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToTextSDXL()
        result = list(step(ds).samples)
        
        assert len(result) == 1
        assert "labels" in result[0].metadata
        assert "caption" in result[0].metadata["labels"]
        assert step.profile == "sdxl"


def test_label_vision_to_text_requires_api_key():
    """Test that missing API keys raise appropriate errors."""
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(Exception) as exc_info:
            LabelVisionToText(model="gemini/gemini-2.5-flash-lite")
        assert "GEMINI_API_KEY" in str(exc_info.value)


def test_label_vision_to_text_validates_profile():
    """Test that invalid profiles raise errors."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        with pytest.raises(Exception) as exc_info:
            LabelVisionToText(profile="invalid_profile")
        assert "Unknown profile" in str(exc_info.value)


def test_label_vision_to_text_content_unchanged(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that image content is not mutated."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        step = LabelVisionToText(profile="sdxl")
        result = list(step(ds).samples)
        
        # Content should be the same object
        assert result[0].content is sample_image
        assert result[0].content.size == sample_image.size
        assert result[0].content.mode == sample_image.mode


def test_label_vision_to_text_template_override(
    sample_image, mock_dspy_captioner, mock_dspy_lm, mock_dspy_context, mock_dspy_image
):
    """Test that template_override is applied correctly."""
    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        # Mock a simple caption
        mock_response = Mock()
        mock_response.caption = "red square"
        mock_dspy_captioner.return_value = mock_response
        
        sample = Sample(id="test1", modality=Modality.IMAGE, content=sample_image)
        ds = Dataset(samples=iter([sample]))
        
        template = "3D render of {raw}, high quality"
        step = LabelVisionToText(profile="sdxl", template_override=template)
        result = list(step(ds).samples)
        
        caption = result[0].metadata["labels"]["caption"]
        assert "3D render of" in caption
        assert "high quality" in caption
        assert "red square" in caption


def test_label_profiles_structure():
    """Test that LABEL_PROFILES has the expected structure."""
    assert "sdxl" in LABEL_PROFILES
    assert "generic" in LABEL_PROFILES
    
    for profile_name, config in LABEL_PROFILES.items():
        assert "template" in config
        assert "max_chars" in config
        assert "system_prompt" in config
        assert "example_format" in config
        assert isinstance(config["max_chars"], int)
        assert config["max_chars"] > 0

