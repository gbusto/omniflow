# Omniflow (Early Preview)

A minimal, composable pipeline for multimodal data prep with single-responsibility steps and predictable chaining.

- Domain-first steps: MeshTransform, MeshClean, MeshQC, ImageTransform, ImageClean, ImageQC
- Clear I/O contracts via StepSignature: input modality, output modality, arity
- Pluggable providers (e.g., Blender) behind small interfaces

This `omniflow/` folder is the intended public OSS surface. Scripts under `scripts/` are convenience runners for local development.

## Core concepts

- Modality: current content flowing through the pipeline
  - `3d_mesh`, `2d_image`, `text`, `metrics` (extensible)
- Arity: how many inputs/outputs a step produces
  - `one_to_one`, `one_to_many`, `many_to_one`
- Step types
  - Transform: mutates content (e.g., render, convert mode)
  - Clean: drops/fixes content based on rules
  - QC: computes metrics/flags, does not mutate content

Each step declares a `StepSignature(input_modality, output_modality, arity)` and is validated during `Pipeline.compile()`.

## Execution model

- Streaming by default: steps consume and yield `Sample` objects lazily.
- Optional batching (default batch_size=1): `Pipeline.run(batch_size=N)` processes up to N items end-to-end, then releases them before loading the next batch. This bounds memory.
- Optional parallelism: `Pipeline.run(num_workers=W)` runs up to W batches concurrently end-to-end (threads; portable, good for I/O-bound). In-flight items ≈ `N * W`.
- Fanout: one-to-many steps expand within the batch. Downstream steps see the expanded items. Keep `views` (or fanout factors) modest or use smaller `batch_size` to bound memory.
- Representations by modality:
  - `3d_mesh`: file path (string). Steps/providers open/process/close per sample.
  - `2d_image`: in-memory `PIL.Image`. Early downscale keeps memory low.
- Persistence: only writer steps (e.g., `DestinationLocal`) save artifacts. This provides natural progress saving. Stage checkpoints and resumability may be added later.

## Providers

3D → 2D screenshots use a provider abstraction:

- `ScreenshotProvider`: returns list of `(image_id, PIL.Image)`
- `BlenderProvider`: headless Blender runner using a tiny helper script to render models “as-is” (original materials)

Blender path resolution:
- Preferred: set `BLENDER_PATH` to your Blender binary
- Fallback: PATH lookup and OS defaults (includes macOS `/Applications/Blender.app/Contents/MacOS/Blender`)

Helper script: `omniflow/blender_scripts/render_as_is.py`
- Loads GLB, positions camera per azimuth/elevation, sets FOV (degrees)
- Adds simple ambient + key light by default
- Renders PNG (transparent if requested)

## Available steps (initial)

Mesh
- `NormalizeMesh` (transform): centers/scales a `trimesh.Trimesh`
- `MeshScreenshots` (transform, one-to-many): renders views via provider
  - Args: `provider`, `elevation`, `azimuth`, `fov`, `size`, `bg`, `verbose`
  - Input: `3d_mesh` (currently expects a path to `.glb`)
  - Output: `2d_image` samples with metadata: `parent.id`, `view.{elevation, azimuth, fov, size, bg, provider}`

Image
- `SetBackground` (transform): composites RGBA over a solid color to RGB
- `SetMode` (transform): converts image mode (e.g., `RGB`/`RGBA`)

Image QC
- `ImageQCCroppedAtEdges` (qc): flags if foreground touches any image border
  - RGBA: uses alpha; RGB: compares to provided BG color with tolerance
  - Writes QC record shape: `metadata["qc"][name] = { ok: bool, cropped: bool, touching_edges: {...}, width, height }`

Writers
- `ImageWriterFolder` (writer transform): writes 2D images to a folder (filenames default to `{id}.png`).

## Quickstart (GLBs → screenshots → background → RGB → QC report)

Use the development script in `scripts/run_pipeline.py`:

```bash
python -m scripts.run_pipeline \
  --models ./path/to/glbs \
  --out ./out \
  --el 15 \
  --az 0 45 90 \
  --size 512 \
  --fov 35 \
  --bg "#d0d0d0" \
  --verbose
```

Outputs:
- PNGs in `--out`
- QC report: `--out/qc_report.json` (override with `--report`)

Notes:
- Set `BLENDER_PATH` if Blender isn’t auto-detected
- Requires Pillow (`pip install pillow`)

## QC usage pattern

Default: QC steps are read-only and annotate metadata only.
- Recommended: QC measure → Clean → QC assert
  - Measure: e.g., `ImageQCCroppedAtEdges`
  - Clean (future): e.g., `ImageCleanDropIfCropped`
  - Assert (optional): QC step with `strict=True` to gate curated runs/CI

### Placement patterns and writers

- Flexible order: you can do `measure → clean → assert` or `measure → assert → clean`.
- Writers: only writer steps persist artifacts; place them where you want outputs.
  - Common: write after the final assert.
  - For checkpoints: write after clean, then continue.
- Assert policies (planned): `fail_on_any` (default), `max_fail_rate`, `on_fail={raise|warn|annotate}`.

## Naming conventions

- Prefix by domain and intent:
  - `MeshTransform*`, `MeshClean*`, `MeshQC*`
  - `ImageTransform*`, `ImageClean*`, `ImageQC*`
- Keep steps small, verb-focused, with clear args and docstrings

## Design choices (so far)

- Small provider interface and registry for pluggability
- Minimal Blender helper (engine autodetect, basic lighting)
- Steps avoid file I/O; scripts/pipelines choose how to persist
- Broadcasting: single `elevation`/`azimuth` values broadcast across views

## Roadmap

- Camera fit: compute distance from bounds and FOV to avoid cropping
- Parallelism: batch/parallel render invocations for throughput
- Observability: structured logs, per-output provenance
- Clean steps: drop/correct based on QC
- Additional providers (e.g., nvdiffrast); more modalities (audio, text)

## Local development

- Provider test:
  ```bash
  python -m scripts.test_blender_provider --model ./some.glb --out ./tmp --transparent --verbose
  ```
- Full pipeline (see Quickstart)
- Optional editable install for cleaner imports:
  ```bash
  pip install -e .
  ```

## Contributing

- Keep steps single-purpose with explicit signatures
- Favor pure transforms and metadata over hidden side effects
- Add concise docstrings (summary, args, I/O, arity, raises)
