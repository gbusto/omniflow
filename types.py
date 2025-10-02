from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator

class Modality(str, Enum):
    """Supported data modalities passed between steps."""
    MESH = "3d_mesh"
    IMAGE = "2d_image"
    TEXT = "text"
    METRICS = "metrics"

Arity = str  # "one_to_one" | "one_to_many" | "many_to_one"

@dataclass
class Sample:
    """A single data item flowing through the pipeline."""
    id: str
    modality: Modality
    content: Any
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Dataset:
    """A lazy stream of samples plus dataset-level metadata."""
    samples: Iterator[Sample]
    metadata: Dict[str, Any] = field(default_factory=dict)
