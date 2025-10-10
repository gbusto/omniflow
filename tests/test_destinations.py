"""Tests for destination writers (no disk I/O, fully mocked)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch, call
import pytest
from pydantic import BaseModel

from omniflow.types import Sample, Modality
from omniflow.utils.destinations import (
    FileRef,
    ImageFileRef,
    DestinationLocal,
    DestinationJSONL,
    DestinationFolderLayout,
    DestinationHF,
    ImageTextRow,
    DestinationJSONLImageText,
    DestinationFolderPairsSD,
)


# ============================================================================
# FileRef Tests
# ============================================================================

def test_file_ref_basic():
    """Test FileRef creation and defaults."""
    ref = FileRef(path_template="data/{id}.txt")
    assert ref.path_template == "data/{id}.txt"
    assert ref.mode == "save"


def test_image_file_ref():
    """Test ImageFileRef with format."""
    ref = ImageFileRef(path_template="images/{id}.jpg", format="jpg")
    assert ref.path_template == "images/{id}.jpg"
    assert ref.format == "jpg"
    assert ref.mode == "save"


# ============================================================================
# DestinationLocal Tests
# ============================================================================

@patch("omniflow.utils.destinations.Image")
def test_destination_local_writes_images(mock_image_module):
    """Test DestinationLocal writes images to disk."""
    # Mock PIL Image
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create sample
    sample = Sample(id="test_001", modality=Modality.IMAGE, content=mock_image, metadata={})
    
    # Mock Path.mkdir and save
    with patch("pathlib.Path.mkdir") as mock_mkdir:
        writer = DestinationLocal(out_dir="./test_out")
        result = list(writer._run([sample]))
    
    # Verify mkdir was called
    mock_mkdir.assert_called()
    
    # Verify image.save was called
    mock_image.save.assert_called_once()
    call_args = mock_image.save.call_args[0][0]
    assert "test_001.png" in str(call_args)
    
    # Verify sample passed through
    assert len(result) == 1
    assert result[0].id == "test_001"


@patch("omniflow.utils.destinations.Image", None)
def test_destination_local_requires_pillow():
    """Test DestinationLocal raises error if PIL not available."""
    sample = Sample(id="test", modality=Modality.IMAGE, content=MagicMock(), metadata={})
    
    writer = DestinationLocal(out_dir="./out")
    with pytest.raises(RuntimeError, match="Pillow is required"):
        list(writer._run([sample]))


# ============================================================================
# DestinationJSONL Tests
# ============================================================================

@patch("omniflow.utils.destinations.Image")
def test_destination_jsonl_basic(mock_image_module):
    """Test DestinationJSONL writes JSONL with external images."""
    # Mock image
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create sample with metadata
    sample = Sample(
        id="img_001",
        modality=Modality.IMAGE,
        content=mock_image,
        metadata={"labels": {"caption": "A red car"}}
    )
    
    # Mock file operations
    mock_file = mock_open()
    with patch("builtins.open", mock_file), \
         patch("pathlib.Path.mkdir"):
        
        # Define schema
        class TestRow(BaseModel):
            id: str
            text: str
        
        writer = DestinationJSONL(
            out_path="data.jsonl",
            media_dir="./media",
            schema_model=TestRow,
            mapping={
                "id": lambda s: s.id,
                "text": lambda s: s.metadata["labels"]["caption"],
            }
        )
        
        result = list(writer._run([sample]))
    
    # Verify JSONL line written
    handle = mock_file()
    written_calls = [c for c in handle.write.call_args_list if c[0][0].strip()]
    assert len(written_calls) > 0
    
    # Parse and verify JSON
    json_line = written_calls[0][0][0].strip()
    data = json.loads(json_line)
    assert data["id"] == "img_001"
    assert data["text"] == "A red car"
    
    # Verify sample passed through
    assert len(result) == 1


def test_destination_jsonl_with_image_file_ref():
    """Test DestinationJSONL handles ImageFileRef correctly."""
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create a proper Image.Image mock class for isinstance
    mock_image_class = MagicMock()
    mock_image_class.Image = type("MockPILImage", (), {})
    mock_image.__class__ = mock_image_class.Image
    
    sample = Sample(
        id="img_002",
        modality=Modality.IMAGE,
        content=mock_image,
        metadata={"labels": {"caption": "Blue sky"}}
    )
    
    mock_file = mock_open()
    with patch("builtins.open", mock_file), \
         patch("pathlib.Path.mkdir"), \
         patch("omniflow.utils.destinations.Image", mock_image_class):
        
        writer = DestinationJSONL(
            out_path="data.jsonl",
            media_dir="./media",
            schema_model=ImageTextRow,
            mapping={
                "id": lambda s: s.id,
                "image_path": lambda s: ImageFileRef(path_template="imgs/{id}.png"),
                "text": lambda s: s.metadata["labels"]["caption"],
                "meta": lambda s: {},
            }
        )
        
        result = list(writer._run([sample]))
    
    # Verify image was saved
    mock_image.save.assert_called()
    
    # Verify JSONL written (check that write was called with JSON data)
    handle = mock_file()
    written_calls = [c for c in handle.write.call_args_list if c[0][0].strip()]
    assert len(written_calls) > 0


@patch("omniflow.utils.destinations.Image")
def test_destination_jsonl_json_array_mode(mock_image_module):
    """Test DestinationJSONL with json_mode='array'."""
    mock_image = MagicMock()
    
    samples = [
        Sample(id=f"s{i}", modality=Modality.IMAGE, content=mock_image, metadata={"val": i})
        for i in range(3)
    ]
    
    class SimpleRow(BaseModel):
        id: str
        val: int
    
    mock_file = mock_open()
    with patch("builtins.open", mock_file), \
         patch("pathlib.Path.mkdir"), \
         patch("json.dump") as mock_json_dump:
        
        writer = DestinationJSONL(
            out_path="data.json",
            media_dir="./m",
            schema_model=SimpleRow,
            mapping={
                "id": lambda s: s.id,
                "val": lambda s: s.metadata["val"],
            },
            json_mode="array"
        )
        
        result = list(writer._run(samples))
    
    # Verify json.dump called with array
    mock_json_dump.assert_called_once()
    written_data = mock_json_dump.call_args[0][0]
    assert len(written_data) == 3
    assert written_data[0]["id"] == "s0"


def test_destination_jsonl_dotted_path_extraction():
    """Test _extract_dotted_path helper."""
    sample = Sample(
        id="test",
        modality=Modality.IMAGE,
        content=None,
        metadata={
            "labels": {
                "caption": "nested value",
                "score": 0.95
            }
        }
    )
    
    writer = DestinationJSONL(
        out_path="x.jsonl",
        media_dir="./m",
        schema_model=ImageTextRow,
        mapping={}
    )
    
    # Test dotted path
    assert writer._extract_dotted_path(sample, "id") == "test"
    assert writer._extract_dotted_path(sample, "metadata.labels.caption") == "nested value"
    assert writer._extract_dotted_path(sample, "metadata.labels.score") == 0.95
    assert writer._extract_dotted_path(sample, "metadata.nonexistent") is None


# ============================================================================
# DestinationFolderLayout Tests
# ============================================================================

def test_destination_folder_layout_image_and_text():
    """Test DestinationFolderLayout writes image + text files."""
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create a proper Image.Image mock class
    mock_image_class = MagicMock()
    mock_image_class.Image = type("MockPILImage", (), {})
    mock_image.__class__ = mock_image_class.Image
    
    sample = Sample(
        id="sample_01",
        modality=Modality.IMAGE,
        content=mock_image,
        metadata={"labels": {"caption": "A sunset"}}
    )
    
    # Mock Path operations
    mock_path_inst = MagicMock()
    mock_path_inst.parent = MagicMock()
    mock_path_inst.parent.mkdir = MagicMock()
    mock_path_inst.write_text = MagicMock()
    
    with patch("pathlib.Path.mkdir"), \
         patch("pathlib.Path.__truediv__", return_value=mock_path_inst), \
         patch("omniflow.utils.destinations.Image", mock_image_class):
        
        writer = DestinationFolderLayout(
            root="./output",
            files=[
                {"template": "images/{id}.png", "source": "content", "format": "png"},
                {"template": "captions/{id}.txt", "source": "metadata.labels.caption"},
            ]
        )
        
        result = list(writer._run([sample]))
    
    # Verify image save called
    mock_image.save.assert_called()
    
    # Verify text write called
    mock_path_inst.write_text.assert_called_once_with("A sunset", encoding="utf-8")
    
    # Verify sample passed through
    assert len(result) == 1


# ============================================================================
# DestinationHF Tests
# ============================================================================

def test_destination_hf_basic():
    """Test DestinationHF creates HF dataset."""
    mock_image = MagicMock()
    
    samples = [
        Sample(id="h1", modality=Modality.IMAGE, content=mock_image, metadata={"labels": {"caption": "Cat"}}),
        Sample(id="h2", modality=Modality.IMAGE, content=mock_image, metadata={"labels": {"caption": "Dog"}}),
    ]
    
    # Mock HF datasets module
    mock_dataset_cls = MagicMock()
    mock_features = MagicMock()
    
    with patch.dict("sys.modules", {
        "datasets": MagicMock(
            Dataset=mock_dataset_cls,
            Features=MagicMock(),
            Image=MagicMock(),
            Audio=MagicMock(),
        )
    }):
        writer = DestinationHF(
            dataset_name="test-ds",
            features={"image": "Image", "text": "string"},
            mapping={
                "image": lambda s: s.content,
                "text": lambda s: s.metadata["labels"]["caption"],
            }
        )
        
        result = list(writer._run(samples))
    
    # Verify Dataset.from_dict called
    mock_dataset_cls.from_dict.assert_called_once()
    
    # Verify samples passed through
    assert len(result) == 2


def test_destination_hf_push_to_hub():
    """Test DestinationHF can push to hub."""
    mock_ds_instance = MagicMock()
    mock_dataset_cls = MagicMock(return_value=mock_ds_instance)
    mock_dataset_cls.from_dict = MagicMock(return_value=mock_ds_instance)
    
    sample = Sample(id="x", modality=Modality.IMAGE, content=MagicMock(), metadata={"labels": {"caption": "Test"}})
    
    with patch.dict("sys.modules", {
        "datasets": MagicMock(
            Dataset=mock_dataset_cls,
            Features=MagicMock(),
            Image=MagicMock(),
        )
    }):
        writer = DestinationHF(
            dataset_name="user/dataset",
            push_to_hub=True,
            mapping={
                "text": lambda s: s.metadata["labels"]["caption"],
            }
        )
        
        list(writer._run([sample]))
    
    # Verify push_to_hub called
    mock_ds_instance.push_to_hub.assert_called_once_with("user/dataset", split="train")


# ============================================================================
# Preset Tests
# ============================================================================

def test_preset_destination_jsonl_image_text():
    """Test DestinationJSONLImageText preset."""
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create a proper Image.Image mock class
    mock_image_class = MagicMock()
    mock_image_class.Image = type("MockPILImage", (), {})
    mock_image.__class__ = mock_image_class.Image
    
    sample = Sample(
        id="preset_01",
        modality=Modality.IMAGE,
        content=mock_image,
        metadata={"labels": {"caption": "Red ball"}, "view": {"elevation": 15}}
    )
    
    mock_file = mock_open()
    with patch("builtins.open", mock_file), \
         patch("pathlib.Path.mkdir"), \
         patch("omniflow.utils.destinations.Image", mock_image_class):
        
        writer = DestinationJSONLImageText(
            out_path="train.jsonl",
            media_dir="./data"
        )
        
        list(writer._run([sample]))
    
    # Verify it's a DestinationJSONL instance
    assert isinstance(writer, DestinationJSONL)
    
    # Verify schema is ImageTextRow
    assert writer.schema_model == ImageTextRow


def test_preset_destination_folder_pairs_sd():
    """Test DestinationFolderPairsSD preset."""
    mock_image = MagicMock()
    mock_image.save = MagicMock()
    
    # Create a proper Image.Image mock class
    mock_image_class = MagicMock()
    mock_image_class.Image = type("MockPILImage", (), {})
    mock_image.__class__ = mock_image_class.Image
    
    sample = Sample(
        id="sd_01",
        modality=Modality.IMAGE,
        content=mock_image,
        metadata={"labels": {"caption": "Landscape"}}
    )
    
    # Mock Path operations
    mock_path_inst = MagicMock()
    mock_path_inst.parent = MagicMock()
    mock_path_inst.parent.mkdir = MagicMock()
    mock_path_inst.write_text = MagicMock()
    
    with patch("pathlib.Path.mkdir"), \
         patch("pathlib.Path.__truediv__", return_value=mock_path_inst), \
         patch("omniflow.utils.destinations.Image", mock_image_class):
        
        writer = DestinationFolderPairsSD(root="./sd_training")
        
        list(writer._run([sample]))
    
    # Verify it's a DestinationFolderLayout instance
    assert isinstance(writer, DestinationFolderLayout)
    
    # Verify files spec
    assert len(writer.files) == 2
    assert writer.files[0]["format"] == "png"
    assert "prompt" in writer.files[1]["template"]

