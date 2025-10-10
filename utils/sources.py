"""First-class dataset sources for Omniflow.

Provides simple constructors that return `omniflow.types.Dataset` for common sources
without requiring users to hand-roll generators in examples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

from ..types import Dataset, Sample, Modality


def SourceHF(
    *,
    modality: str,
    dataset: str,
    config: Optional[str] = None,
    split: str = "val",
    streaming: bool = True,
    limit: Optional[int] = None,
    image_field: str = "image",
    cache_dir: Optional[str] = None,
) -> Dataset:
    """Create a Dataset streaming samples from a Hugging Face dataset.

    Currently supports modality="2d_image" (PIL.Image in `image_field`).
    - When `streaming=True`, uses HF streaming and, if `limit` is set, applies `.take(limit)`.
      For large sharded datasets, shard metadata may still be resolved and part of the first
      shard may download, but iteration stops after `limit` samples.
    - When `streaming=False`, uses split slicing (e.g., "val[:10]") to fetch only
      the requested number of samples.
    """
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError("`datasets` package is required for SourceHF (pip install datasets)") from exc

    try:
        target_modality = Modality(modality)
    except Exception:
        raise ValueError(f"Unsupported modality for SourceHF: {modality}")

    if target_modality != Modality.IMAGE:
        raise ValueError(f"SourceHF only supports 2d_image for now; got {modality}")

    # Build a small materialized list (up to `limit`) for simplicity and reliability
    samples_list: list[Sample] = []

    if streaming:
        ds = load_dataset(dataset, config, split=split, streaming=True, cache_dir=cache_dir)
        if limit is not None:
            ds = ds.take(limit)
        for i, row in enumerate(ds):
            img = row[image_field]
            samples_list.append(
                Sample(
                    id=f"{dataset.replace('/','_')}_{i}",
                    modality=target_modality,
                    content=img,
                    metadata={"source": dataset},
                )
            )
            if limit is not None and len(samples_list) >= limit:
                break
    else:
        split_expr = f"{split}[:{limit}]" if limit is not None else split
        # Non-streaming uses Arrow caching; prefer reusing cached shards if present
        from datasets import DownloadConfig
        dlc = DownloadConfig(cache_dir=cache_dir, resume_download=True)
        ds = load_dataset(dataset, config, split=split_expr, cache_dir=cache_dir, download_config=dlc)
        for i, row in enumerate(ds):
            img = row[image_field]
            samples_list.append(
                Sample(
                    id=f"{dataset.replace('/','_')}_{i}",
                    modality=target_modality,
                    content=img,
                    metadata={"source": dataset},
                )
            )
            if limit is not None and len(samples_list) >= limit:
                break

    return Dataset(samples=iter(samples_list))


def SourceFolder(
    *,
    modality: str,
    path: str | Path,
    pattern: str = "*",
    recursive: bool = True,
    representation: str = "object",  # "object" | "path"
) -> Dataset:
    """Create a Dataset streaming samples from a local folder.

    - modality="2d_image": loads PIL.Image for each matching file (pattern e.g., "*.png").
    - modality="3d_mesh": yields file paths (str) for each matching file (pattern e.g., "*.glb").
    """
    try:
        target_modality = Modality(modality)
    except Exception:
        raise ValueError(f"Unsupported modality for SourceFolder: {modality}")

    base = Path(path)
    if not base.exists():
        raise FileNotFoundError(f"SourceFolder not found: {base}")
    files = sorted(base.rglob(pattern) if recursive else base.glob(pattern))

    def gen() -> Iterator[Sample]:
        for fp in files:
            if target_modality == Modality.IMAGE:
                try:
                    from PIL import Image  # lazy import
                except Exception as exc:
                    raise RuntimeError("Pillow is required for image SourceFolder") from exc
                if representation == "object":
                    try:
                        img = Image.open(fp).convert("RGBA") if fp.suffix.lower() in {".png"} else Image.open(fp)
                        yield Sample(id=fp.stem, modality=target_modality, content=img, metadata={"path": str(fp)})
                    except Exception:
                        continue
                else:
                    yield Sample(id=fp.stem, modality=target_modality, content=str(fp), metadata={"path": str(fp)})
            elif target_modality == Modality.MESH:
                if representation == "object":
                    try:
                        import trimesh
                        mesh = trimesh.load(str(fp), force="mesh")
                        yield Sample(id=fp.stem, modality=target_modality, content=mesh, metadata={"path": str(fp)})
                    except Exception:
                        continue
                else:
                    yield Sample(id=fp.stem, modality=target_modality, content=str(fp), metadata={"path": str(fp)})
            else:
                raise ValueError(f"SourceFolder only supports 2d_image and 3d_mesh for now; got {modality}")

    return Dataset(samples=gen())


