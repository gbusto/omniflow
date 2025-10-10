"""Omniflow: Composable pipeline for multimodal training data prep."""

# Core types
from .types import Sample, Dataset, Modality
from .pipeline import Pipeline
from .step import PipelineStep, StepSignature, StepType

# Destinations and file refs
from .utils.destinations import (
    FileRef,
    ImageFileRef,
    DestinationLocal,
    DestinationJSONL,
    DestinationFolderLayout,
    DestinationHF,
    # Preset schemas
    ImageTextRow,
    Image2ImageRow,
    ChatMessage,
    ChatRow,
    # Preset writers
    DestinationJSONLImageText,
    DestinationFolderPairsSD,
    DestinationJSONLImage2Image,
    DestinationJSONLChat,
    DestinationHFImageText,
)

__all__ = [
    # Core
    "Sample",
    "Dataset",
    "Modality",
    "Pipeline",
    "PipelineStep",
    "StepSignature",
    "StepType",
    # Destinations
    "FileRef",
    "ImageFileRef",
    "DestinationLocal",
    "DestinationJSONL",
    "DestinationFolderLayout",
    "DestinationHF",
    "ImageTextRow",
    "Image2ImageRow",
    "ChatMessage",
    "ChatRow",
    "DestinationJSONLImageText",
    "DestinationFolderPairsSD",
    "DestinationJSONLImage2Image",
    "DestinationJSONLChat",
    "DestinationHFImageText",
]

