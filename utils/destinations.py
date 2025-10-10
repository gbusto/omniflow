"""Output destinations for training data with flexible schema mapping.

Provides:
- Base file reference types (FileRef, ImageFileRef)
- Core writers (DestinationJSONL, DestinationFolderLayout, DestinationHF, DestinationLocal)
- Presets for common training tasks (SDXL, I2I, Chat)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Iterator
from pydantic import BaseModel

from ..types import Sample, Dataset, Modality
from ..step import PipelineStep, StepSignature, StepType

try:
    from PIL import Image
except ImportError:
    Image = None


# ============================================================================
# File Reference Types
# ============================================================================

class FileRef(BaseModel):
    """Reference to a file that should be saved alongside structured data.
    
    Used to specify how media files should be saved when writing training data.
    
    Args:
        path_template: Template for file path, supports {id} placeholder (e.g., ``"images/{id}.png"``)
        mode: How to handle the file:
            - ``"save"``: Write content to disk
            - ``"path"``: Assume file exists, just record path
            - ``"base64"``: Encode as base64 (future)
            - ``"url"``: Reference by URL (future)
    
    Example:
        >>> FileRef(path_template="data/{id}.txt", mode="save")
    """
    path_template: str
    mode: Literal["save", "path", "base64", "url"] = "save"


class ImageFileRef(FileRef):
    """Reference to an image file with format specification.
    
    Extends FileRef with image-specific options like format.
    
    Args:
        path_template: Template for file path (e.g., ``"images/{id}.png"``)
        format: Image format to save (``"png"``, ``"jpg"``, ``"webp"``)
        mode: How to handle the file (see FileRef)
    
    Example:
        >>> ImageFileRef(path_template="images/{id}.jpg", format="jpg")
    """
    format: Literal["png", "jpg", "webp"] = "png"


# ============================================================================
# Core Writers
# ============================================================================

class DestinationLocal(PipelineStep):
    """Simple local writer for images to a folder.
    
    Writes images to disk as PNGs (or other formats via filename_template).
    Useful for basic pipelines or as a checkpoint writer.
    
    Args:
        out_dir: Output directory path
        filename_template: Template for filenames, supports {id} placeholder
        name: Step name for provenance
    
    Example:
        >>> from omniflow.utils.destinations import DestinationLocal
        >>> writer = DestinationLocal(out_dir="./output")
    """
    def __init__(self, out_dir: str | Path, filename_template: str = "{id}.png", name: str = "dest.local", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.out_dir = Path(out_dir)
        self.filename_template = filename_template

    def preflight(self) -> None:
        # Verify we can create the directory and write a tiny sentinel
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            sentinel = self.out_dir / ".omniflow_write_test"
            sentinel.write_text("ok")
            sentinel.unlink(missing_ok=True)
        except Exception as e:
            raise RuntimeError(f"DestinationLocal preflight failed for '{self.out_dir}': {e}") from e

    def _run(self, samples: Iterator[Sample], **params):
        if Image is None:
            raise RuntimeError("Pillow is required for DestinationLocal (pip install pillow)")

        out_dir = Path(params.get("out_dir", self.out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        filename_template = params.get("filename_template", self.filename_template)

        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"DestinationLocal currently only supports 2d_image; got {sample.modality.value}")
            img = sample.content
            if not hasattr(img, "save"):
                raise ValueError("Expected PIL.Image-like object with save()")
            fname = filename_template.format(id=sample.id)
            img.save(str(out_dir / fname))
            yield sample


class DestinationJSONL(PipelineStep):
    """Write samples to JSONL with optional external media files.
    
    Flexible schema-driven writer that maps Sample fields to a Pydantic model
    and writes one JSON line per sample. Handles media files (images, audio, etc.)
    by saving them to disk and recording relative paths.
    
    Args:
        out_path: Output JSONL file path
        media_dir: Root directory for media files
        schema_model: Pydantic model defining the output record shape
        mapping: Dict mapping schema fields to sample extractors (dotted paths or lambdas)
        json_mode: ``"lines"`` for JSONL, ``"array"`` for JSON array
        name: Step name for provenance
    
    Example:
        >>> from pydantic import BaseModel
        >>> from omniflow.utils.destinations import DestinationJSONL, ImageFileRef
        >>> 
        >>> class ImageCaptionRow(BaseModel):
        ...     id: str
        ...     image_path: str
        ...     caption: str
        >>> 
        >>> writer = DestinationJSONL(
        ...     out_path="data.jsonl",
        ...     media_dir="./out",
        ...     schema_model=ImageCaptionRow,
        ...     mapping={
        ...         "id": lambda s: s.id,
        ...         "image_path": lambda s: ImageFileRef(path_template="images/{id}.png"),
        ...         "caption": lambda s: s.metadata["labels"]["caption"],
        ...     }
        ... )
    """
    
    def __init__(
        self,
        out_path: str | Path,
        media_dir: str | Path,
        schema_model: type[BaseModel],
        mapping: Dict[str, str | Callable[[Sample], Any]],
        json_mode: Literal["lines", "array"] = "lines",
        name: str = "dest.jsonl",
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.IMAGE,  # Primary modality; flexible via mapping
            output_modality=Modality.IMAGE,
            arity="one_to_one"
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.out_path = Path(out_path)
        self.media_dir = Path(media_dir)
        self.schema_model = schema_model
        self.mapping = mapping
        self.json_mode = json_mode

    def preflight(self) -> None:
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self.media_dir.mkdir(parents=True, exist_ok=True)
            s1 = self.out_path.parent / ".omniflow_write_test"
            s1.write_text("ok")
            s1.unlink(missing_ok=True)
            s2 = self.media_dir / ".omniflow_write_test"
            s2.write_text("ok")
            s2.unlink(missing_ok=True)
        except Exception as e:
            raise RuntimeError(f"DestinationJSONL preflight failed: {e}") from e
        
    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        out_path = Path(params.get("out_path", self.out_path))
        media_dir = Path(params.get("media_dir", self.media_dir))
        
        # Ensure directories exist
        out_path.parent.mkdir(parents=True, exist_ok=True)
        media_dir.mkdir(parents=True, exist_ok=True)
        
        # Open output file
        mode = "w"
        rows = []
        
        with open(out_path, mode, encoding="utf-8") as f:
            if self.json_mode == "array":
                # Collect all rows for JSON array
                pass  # Will write at end
            
            for sample in samples:
                # Build record from mapping
                record_data = {}
                for field_name, extractor in self.mapping.items():
                    if callable(extractor):
                        value = extractor(sample)
                    elif isinstance(extractor, str):
                        # Dotted path extraction
                        value = self._extract_dotted_path(sample, extractor)
                    else:
                        value = extractor
                    
                    # Handle FileRef types
                    if isinstance(value, FileRef):
                        value = self._handle_file_ref(value, sample, media_dir)
                    
                    record_data[field_name] = value
                
                # Validate and serialize
                record = self.schema_model(**record_data)
                row_json = record.model_dump()
                
                if self.json_mode == "lines":
                    f.write(json.dumps(row_json, ensure_ascii=False) + "\n")
                else:
                    rows.append(row_json)
                
                # Yield sample unchanged for downstream steps
                yield sample
            
            # Write JSON array if needed
            if self.json_mode == "array":
                json.dump(rows, f, ensure_ascii=False, indent=2)
    
    def _extract_dotted_path(self, sample: Sample, path: str) -> Any:
        """Extract value from sample using dotted path (e.g., 'metadata.labels.caption')."""
        parts = path.split(".")
        current = sample
        for part in parts:
            if hasattr(current, part):
                current = getattr(current, part)
            elif isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current
    
    def _handle_file_ref(self, file_ref: FileRef, sample: Sample, media_dir: Path) -> str:
        """Process FileRef and return the path to record."""
        # Resolve template
        path_str = file_ref.path_template.format(id=sample.id)
        full_path = media_dir / path_str
        
        if file_ref.mode == "save":
            # Save the content
            full_path.parent.mkdir(parents=True, exist_ok=True)
            
            if isinstance(file_ref, ImageFileRef):
                if Image is None:
                    raise RuntimeError("Pillow required for image saving (pip install pillow)")
                if not isinstance(sample.content, Image.Image):
                    raise ValueError(f"Expected PIL.Image for ImageFileRef, got {type(sample.content)}")
                sample.content.save(full_path, format=file_ref.format.upper())
            else:
                # Generic file write for other types
                if isinstance(sample.content, str):
                    full_path.write_text(sample.content, encoding="utf-8")
                elif isinstance(sample.content, bytes):
                    full_path.write_bytes(sample.content)
                else:
                    raise ValueError(f"Cannot save content type {type(sample.content)}")
        
        # Return relative path
        return path_str


class DestinationFolderLayout(PipelineStep):
    """Write samples to a strict file/folder layout without metadata files.
    
    Useful for training frameworks that expect specific folder structures
    (e.g., SD/SDXL: ``image.png`` + ``prompt.txt`` pairs in separate folders).
    
    Args:
        root: Root directory for output
        files: List of file specifications, each with:
            - ``template``: Path template with {id} placeholder
            - ``source``: ``"content"`` or dotted metadata path or callable
            - ``format``: Optional file format (``"png"``, ``"jpg"``, ``"webp"`` for images)
        name: Step name for provenance
    
    Example:
        >>> from omniflow.utils.destinations import DestinationFolderLayout
        >>> writer = DestinationFolderLayout(
        ...     root="./out",
        ...     files=[
        ...         {"template": "images/{id}.png", "source": "content", "format": "png"},
        ...         {"template": "prompts/{id}.txt", "source": "metadata.labels.caption"},
        ...     ]
        ... )
    """
    
    def __init__(
        self,
        root: str | Path,
        files: List[Dict[str, Any]],
        name: str = "dest.folder_layout",
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one"
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.root = Path(root)
        self.files = files

    def preflight(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            s = self.root / ".omniflow_write_test"
            s.write_text("ok")
            s.unlink(missing_ok=True)
        except Exception as e:
            raise RuntimeError(f"DestinationFolderLayout preflight failed for '{self.root}': {e}") from e
        
    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        root = Path(params.get("root", self.root))
        root.mkdir(parents=True, exist_ok=True)
        
        for sample in samples:
            for file_spec in self.files:
                template = file_spec["template"]
                source = file_spec["source"]
                file_format = file_spec.get("format")
                
                # Resolve path
                path_str = template.format(id=sample.id)
                full_path = root / path_str
                full_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Extract content
                if source == "content":
                    content = sample.content
                elif isinstance(source, str):
                    # Dotted path
                    content = self._extract_dotted_path(sample, source)
                elif callable(source):
                    content = source(sample)
                else:
                    content = source
                
                # Write file
                if file_format in ("png", "jpg", "webp") and Image is not None:
                    if isinstance(content, Image.Image):
                        content.save(full_path, format=file_format.upper())
                    else:
                        raise ValueError(f"Expected PIL.Image for format {file_format}")
                elif isinstance(content, str):
                    full_path.write_text(content, encoding="utf-8")
                elif isinstance(content, bytes):
                    full_path.write_bytes(content)
                else:
                    raise ValueError(f"Cannot write content type {type(content)}")
            
            yield sample
    
    def _extract_dotted_path(self, sample: Sample, path: str) -> Any:
        """Extract value from sample using dotted path."""
        parts = path.split(".")
        current = sample
        for part in parts:
            if hasattr(current, part):
                current = getattr(current, part)
            elif isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current


class DestinationHF(PipelineStep):
    """Export samples to HuggingFace Dataset format.
    
    Optional export for publishing or sharing datasets. Most researchers
    still reshape HF datasets for their specific training setup.
    
    Args:
        dataset_name: Name for the dataset (None for local-only)
        split: Dataset split name (``"train"``, ``"validation"``, ``"test"``)
        features: Dict of feature names to types (``"Image"``, ``"Audio"``, ``"string"``, etc.)
        push_to_hub: Whether to push to HuggingFace Hub (requires ``HF_TOKEN`` env var)
        mapping: Dict mapping feature names to sample extractors (callables)
        name: Step name for provenance
    
    Example:
        >>> from omniflow.utils.destinations import DestinationHF
        >>> writer = DestinationHF(
        ...     dataset_name="my-dataset",
        ...     split="train",
        ...     features={"image": "Image", "text": "string"},
        ...     push_to_hub=False,
        ...     mapping={
        ...         "image": lambda s: s.content,
        ...         "text": lambda s: s.metadata["labels"]["caption"],
        ...     }
        ... )
    """
    
    def __init__(
        self,
        dataset_name: Optional[str] = None,
        split: str = "train",
        features: Optional[Dict[str, str]] = None,
        push_to_hub: bool = False,
        mapping: Optional[Dict[str, Callable[[Sample], Any]]] = None,
        name: str = "dest.hf",
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one"
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.dataset_name = dataset_name
        self.split = split
        self.features = features or {}
        self.push_to_hub = push_to_hub
        self.mapping = mapping or {}
        
    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        try:
            from datasets import Dataset, Features, Image as HFImage, Audio as HFAudio
        except ImportError:
            raise RuntimeError("datasets package required for DestinationHF (pip install datasets)")
        
        # Collect all samples
        rows = []
        for sample in samples:
            row = {}
            for field_name, extractor in self.mapping.items():
                value = extractor(sample) if callable(extractor) else extractor
                row[field_name] = value
            rows.append(row)
            yield sample  # Pass through
        
        # Build HF features
        hf_features = {}
        for fname, ftype in self.features.items():
            if ftype == "Image":
                hf_features[fname] = HFImage()
            elif ftype == "Audio":
                hf_features[fname] = HFAudio()
            # Add more as needed; defaults to inferred types
        
        # Create dataset
        if hf_features:
            ds = Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0].keys()}, features=Features(hf_features))
        else:
            ds = Dataset.from_dict({k: [r[k] for r in rows] for k in rows[0].keys()})
        
        # Optionally push to hub
        if self.push_to_hub and self.dataset_name:
            ds.push_to_hub(self.dataset_name, split=self.split)


# ============================================================================
# Presets for Common Training Tasks
# ============================================================================

class ImageTextRow(BaseModel):
    """Schema for image-text pairs (SDXL, Diffusers, VLM training).
    
    Fields:
        id: Unique sample identifier
        image_path: Relative path to the image file
        text: Caption or prompt text
        meta: Optional metadata dict for provenance
    """
    id: str
    image_path: str
    text: str
    meta: dict = {}


class Image2ImageRow(BaseModel):
    """Schema for image-to-image tasks (conditioning, IP-Adapter, I2I).
    
    Fields:
        id: Unique sample identifier
        input_image_path: Relative path to input/conditioning image
        target_image_path: Relative path to target/output image
        text: Optional caption or prompt text
        meta: Optional metadata dict for provenance
    """
    id: str
    input_image_path: str
    target_image_path: str
    text: Optional[str] = None
    meta: dict = {}


class ChatMessage(BaseModel):
    """Single chat message with optional image.
    
    Fields:
        role: Message role (``"system"``, ``"user"``, ``"assistant"``)
        content: Message text content
        image_path: Optional relative path to associated image
    """
    role: Literal["system", "user", "assistant"]
    content: str
    image_path: Optional[str] = None


class ChatRow(BaseModel):
    """Schema for chat/conversation datasets (LLM, VLM chat tuning).
    
    Fields:
        id: Unique sample identifier
        messages: List of chat messages (system, user, assistant)
        meta: Optional metadata dict for provenance
    """
    id: str
    messages: List[ChatMessage]
    meta: dict = {}


def DestinationJSONLImageText(
    out_path: str | Path = "data.jsonl",
    media_dir: str | Path = "./out",
    caption_field: str = "labels.caption",
    **kwargs
) -> DestinationJSONL:
    """Preset for SDXL/Diffusers text→image training (image + caption JSONL).
    
    Writes a JSONL file where each line contains:
    - ``id``: Sample identifier
    - ``image_path``: Path to saved image
    - ``text``: Caption from metadata
    - ``meta``: View metadata (elevation, azimuth, etc.)
    
    Args:
        out_path: Output JSONL file path
        media_dir: Root directory for saving images
        caption_field: Dotted path to caption in metadata (default: ``"labels.caption"``)
        **kwargs: Additional arguments passed to DestinationJSONL
    
    Returns:
        Configured DestinationJSONL writer
    
    Example:
        >>> from omniflow.utils.destinations import DestinationJSONLImageText
        >>> writer = DestinationJSONLImageText(
        ...     out_path="sdxl_data.jsonl",
        ...     media_dir="./images"
        ... )
    """
    return DestinationJSONL(
        out_path=out_path,
        media_dir=media_dir,
        schema_model=ImageTextRow,
        mapping={
            "id": lambda s: s.id,
            "image_path": lambda s: ImageFileRef(path_template="images/{id}.png", format="png"),
            "text": lambda s: s.metadata.get("labels", {}).get("caption", ""),
            "meta": lambda s: {"view": s.metadata.get("view", {})},
        },
        **kwargs
    )


def DestinationFolderPairsSD(
    root: str | Path = "./out",
    image_template: str = "images/{id}.png",
    prompt_template: str = "prompts/{id}.txt",
    caption_field: str = "labels.caption",
    image_format: str = "png",
    **kwargs
) -> DestinationFolderLayout:
    """Preset for SD/SDXL folder-pair training (image.png + prompt.txt).
    
    Creates a folder structure with separate images and prompts:
    - ``images/{id}.png``: Saved image
    - ``prompts/{id}.txt``: Caption text file
    
    Args:
        root: Output root directory
        image_template: Path template for images (default: ``"images/{id}.png"``)
        prompt_template: Path template for prompts (default: ``"prompts/{id}.txt"``)
        caption_field: Dotted path to caption in metadata (default: ``"labels.caption"``)
        image_format: Image format (``"png"``, ``"jpg"``, ``"webp"``)
        **kwargs: Additional arguments passed to DestinationFolderLayout
    
    Returns:
        Configured DestinationFolderLayout writer
    
    Example:
        >>> from omniflow.utils.destinations import DestinationFolderPairsSD
        >>> writer = DestinationFolderPairsSD(root="./sdxl_training")
    """
    return DestinationFolderLayout(
        root=root,
        files=[
            {"template": image_template, "source": "content", "format": image_format},
            {"template": prompt_template, "source": f"metadata.{caption_field}"},
        ],
        **kwargs
    )


def DestinationJSONLImage2Image(
    out_path: str | Path = "i2i.jsonl",
    media_dir: str | Path = "./out",
    input_image_field: str = "conditioning_image",
    caption_field: str = "labels.caption",
    **kwargs
) -> DestinationJSONL:
    """Preset for image-to-image training with conditioning (I2I, IP-Adapter).
    
    Writes a JSONL file where each line contains:
    - ``id``: Sample identifier
    - ``input_image_path``: Path to conditioning/input image
    - ``target_image_path``: Path to target/output image
    - ``text``: Optional caption
    - ``meta``: View metadata
    
    Args:
        out_path: Output JSONL file path
        media_dir: Root directory for saving images
        input_image_field: Metadata field for conditioning image
        caption_field: Dotted path to caption in metadata
        **kwargs: Additional arguments passed to DestinationJSONL
    
    Returns:
        Configured DestinationJSONL writer
    
    Example:
        >>> from omniflow.utils.destinations import DestinationJSONLImage2Image
        >>> writer = DestinationJSONLImage2Image(
        ...     out_path="i2i_data.jsonl",
        ...     media_dir="./images"
        ... )
    """
    return DestinationJSONL(
        out_path=out_path,
        media_dir=media_dir,
        schema_model=Image2ImageRow,
        mapping={
            "id": lambda s: s.id,
            "input_image_path": lambda s: ImageFileRef(path_template="cond/{id}.png", format="png"),
            "target_image_path": lambda s: ImageFileRef(path_template="targets/{id}.png", format="png"),
            "text": lambda s: s.metadata.get("labels", {}).get("caption"),
            "meta": lambda s: {"view": s.metadata.get("view", {})},
        },
        **kwargs
    )


def DestinationJSONLChat(
    out_path: str | Path = "chat.jsonl",
    media_dir: str | Path = "./out",
    caption_field: str = "labels.caption",
    system_message: str = "You are a helpful assistant.",
    **kwargs
) -> DestinationJSONL:
    """Preset for chat/conversation datasets (LLM, multimodal chat tuning).
    
    Writes a JSONL file where each line contains:
    - ``id``: Sample identifier
    - ``messages``: List of chat messages (system, user)
    - ``meta``: Source metadata
    
    Args:
        out_path: Output JSONL file path
        media_dir: Root directory for saving images
        caption_field: Dotted path to caption in metadata
        system_message: System message for chat conversations
        **kwargs: Additional arguments passed to DestinationJSONL
    
    Returns:
        Configured DestinationJSONL writer
    
    Example:
        >>> from omniflow.utils.destinations import DestinationJSONLChat
        >>> writer = DestinationJSONLChat(
        ...     out_path="chat_data.jsonl",
        ...     system_message="You are an expert assistant."
        ... )
    """
    return DestinationJSONL(
        out_path=out_path,
        media_dir=media_dir,
        schema_model=ChatRow,
        mapping={
            "id": lambda s: s.id,
            "messages": lambda s: [
                ChatMessage(role="system", content=system_message),
                ChatMessage(
                    role="user",
                    content=s.metadata.get("labels", {}).get("caption", ""),
                ),
            ],
            "meta": lambda s: {"source": s.metadata.get("source")},
        },
        **kwargs
    )


def DestinationHFImageText(
    dataset_name: Optional[str] = None,
    split: str = "train",
    push_to_hub: bool = False,
    caption_field: str = "labels.caption",
    **kwargs
) -> DestinationHF:
    """Preset for HuggingFace image-text dataset export.
    
    Creates a HuggingFace Dataset with:
    - ``image``: PIL Image
    - ``text``: Caption text
    
    Args:
        dataset_name: Name for the dataset (None for local-only)
        split: Dataset split name (default: ``"train"``)
        push_to_hub: Whether to push to HuggingFace Hub (requires ``HF_TOKEN``)
        caption_field: Dotted path to caption in metadata
        **kwargs: Additional arguments passed to DestinationHF
    
    Returns:
        Configured DestinationHF writer
    
    Example:
        >>> from omniflow.utils.destinations import DestinationHFImageText
        >>> writer = DestinationHFImageText(
        ...     dataset_name="username/my-dataset",
        ...     push_to_hub=True
        ... )
    """
    return DestinationHF(
        dataset_name=dataset_name,
        split=split,
        features={"image": "Image", "text": "string"},
        push_to_hub=push_to_hub,
        mapping={
            "image": lambda s: s.content,
            "text": lambda s: s.metadata.get("labels", {}).get("caption", ""),
        },
        **kwargs
    )


