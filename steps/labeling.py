"""Labeling steps: attach labels/captions/tags to samples via metadata enrichment.

These steps do NOT mutate content; they add structured metadata that downstream
steps and writers can use. Labeling typically happens late in the pipeline
(after transforms and QC) to ensure labels reflect the final content.
"""

from typing import Iterator, Optional, Dict, Any
import os

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError
from ..provider_registry import provider_registry

try:
    from PIL import Image
except ImportError:
    Image = None


# Label profiles: minimal presets; prefer custom_prompt for full control
LABEL_PROFILES = {
    "sdxl": {
        "template": "{raw}",
        "max_chars": 220,
        "system_prompt": (
            "You are an expert at writing concise, descriptive captions for images used in SDXL training. "
            "Describe the main subject, style, composition, lighting, and notable details. "
            "Be specific but concise. Use natural language, avoid excessive adjectives. "
            "Focus on visual elements that would help train a text-to-image model."
        ),
        "example_format": "A 3D render of a red sports car on a city street at sunset, realistic lighting, high detail",
    },
    "generic": {
        "template": "{raw}",
        "max_chars": 256,
        "system_prompt": (
            "You are an expert at writing clear, descriptive image captions. "
            "Describe what you see in the image concisely and accurately."
        ),
        "example_format": "A red sports car on a city street at sunset",
    },
}


class LabelingStep(PipelineStep):
    """Base class for labeling steps that enrich metadata without mutating content."""
    pass


class LabelVisionToText(LabelingStep):
    """Generate text captions for images using AI vision models.
    
    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image, unchanged; caption added to metadata)
    Arity: one_to_one
    
    Routes to a caption provider (Gemini, OpenAI) to generate captions based
    on style profiles and custom guidance.
    
    Args:
        provider: Caption provider alias (e.g., "gemini", "openai")
        model: Model name for the provider (e.g., "gemini-2.5-flash-lite", "gpt-4o-mini")
        profile: Label style profile ("sdxl", "generic")
        field: Metadata key to store caption (default: "labels.caption")
        template_override: Optional custom template string with {raw} placeholder
        max_chars_override: Optional custom character limit
        max_tokens: Optional token cap using simple whitespace tokenization
        overwrite: Whether to overwrite existing captions
        custom_prompt: Optional custom guidance prompt (completely overrides profile guidance)
        context_hint: Optional hint about the image type (e.g., "3D render")
        
    Example:
        >>> # Basic usage with Gemini
        >>> LabelVisionToText(
        ...     provider="gemini",
        ...     model="gemini-2.5-flash-lite",
        ...     profile="sdxl"
        ... )
        >>> 
        >>> # OpenAI with custom context
        >>> LabelVisionToText(
        ...     provider="openai",
        ...     model="gpt-4o-mini",
        ...     profile="sdxl",
        ...     context_hint="3D block model render"
        ... )
    
    Environment Variables:
        GEMINI_API_KEY: Required for provider="gemini"
        OPENAI_API_KEY: Required for provider="openai"
    """
    
    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-2.5-flash-lite",
        profile: str = "sdxl",
        field: str = "labels.caption",
        template_override: Optional[str] = None,
        max_chars_override: Optional[int] = None,
        max_tokens: Optional[int] = None,
        overwrite: bool = False,
        custom_prompt: Optional[str] = None,
        context_hint: Optional[str] = None,
        name: str = "label.vision_to_text",
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one"
        )
        super().__init__(name, StepType.LABEL, signature, **common_params)
        
        if Image is None:
            raise RuntimeError(
                "Pillow is required for LabelVisionToText. Install with: pip install pillow"
            )
        
        self.provider_alias = provider
        self.model = model
        self.profile = profile
        self.field = field
        self.template_override = template_override
        self.max_chars_override = max_chars_override
        self.max_tokens = max_tokens
        self.overwrite = bool(overwrite)
        self.custom_prompt = custom_prompt
        self.context_hint = context_hint
        self._provider = None  # Cached provider instance
        
        # Validate/normalize profile (alias stable_diffusion -> sdxl)
        if profile == "stable_diffusion":
            self.profile = "sdxl"
        if self.profile not in LABEL_PROFILES:
            raise PipelineConfigError(
                f"Unknown profile '{self.profile}'. Choose from: {', '.join(LABEL_PROFILES.keys())}"
            )
    
    def preflight(self) -> None:
        """Validate caption provider is available and can run."""
        try:
            self._provider = provider_registry.get(kind="model", alias=self.provider_alias)
            self._provider.preflight()
        except Exception as e:
            available = provider_registry.list(kind="model", capability="caption")
            raise RuntimeError(
                f"Caption provider '{self.provider_alias}' failed preflight. "
                f"Available providers: {available}. Error: {e}"
            ) from e
    
    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        # Merge params
        provider_alias = params.get("provider", self.provider_alias)
        model = params.get("model", self.model)
        profile = params.get("profile", self.profile)
        field = params.get("field", self.field)
        template_override = params.get("template_override", self.template_override)
        max_chars_override = params.get("max_chars_override", self.max_chars_override)
        max_tokens = params.get("max_tokens", self.max_tokens)
        overwrite = bool(params.get("overwrite", self.overwrite))
        custom_prompt = params.get("custom_prompt", self.custom_prompt)
        context_hint = params.get("context_hint", self.context_hint)
        
        # Get provider (use cached if alias hasn't changed)
        if self._provider is None or provider_alias != self.provider_alias:
            self._provider = provider_registry.get(kind="model", alias=provider_alias)
        
        # Get profile config
        profile_config = LABEL_PROFILES.get(profile, LABEL_PROFILES["generic"])
        template = template_override or profile_config["template"]
        max_chars = max_chars_override or profile_config["max_chars"]
        system_prompt = profile_config["system_prompt"]
        
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise PipelineConfigError(
                    f"Expected 2d_image, got {sample.modality.value} for {self.name}"
                )
            
            img = sample.content
            if not isinstance(img, Image.Image):
                raise PipelineConfigError(
                    f"Expected PIL.Image, got {type(img)} for {self.name}"
                )
            
            try:
                # Respect existing caption when overwrite is False
                if not overwrite:
                    # Check nested field presence
                    existing = sample.metadata
                    for part in field.split("."):
                        if isinstance(existing, dict) and part in existing:
                            existing = existing[part]
                        else:
                            existing = None
                            break
                    if isinstance(existing, str) and existing.strip():
                        # Skip generation; pass through
                        yield Sample(id=sample.id, modality=sample.modality, content=img, metadata=sample.metadata)
                        continue
                # Build guidance prompt
                if custom_prompt:
                    # User provided custom prompt takes precedence
                    guidance = custom_prompt
                else:
                    # Use profile-based guidance
                    guidance_parts = [system_prompt]
                    if context_hint:
                        guidance_parts.append(f"\nContext: {context_hint}")
                    guidance_parts.append(f"\nExample format: {profile_config['example_format']}")
                    guidance = "\n".join(guidance_parts)
                
                # Generate caption using provider
                raw_caption = self._provider.caption(
                    image=img,
                    model=model,
                    guidance=guidance,
                    max_tokens=max_tokens
                )
                
                # Apply character limit
                if len(raw_caption) > max_chars:
                    # Truncate at last complete sentence or word within limit
                    truncated = raw_caption[:max_chars]
                    last_period = truncated.rfind('.')
                    last_space = truncated.rfind(' ')
                    if last_period > max_chars * 0.7:  # If sentence is mostly complete
                        raw_caption = truncated[:last_period + 1]
                    elif last_space > 0:
                        raw_caption = truncated[:last_space]
                    else:
                        raw_caption = truncated
                
                # Optional token cap (simple whitespace tokenization)
                if isinstance(max_tokens, int) and max_tokens > 0:
                    words = raw_caption.split()
                    if len(words) > max_tokens:
                        raw_caption = " ".join(words[:max_tokens])
                
                # Apply template
                final_caption = template.format(raw=raw_caption)
                
                # Store in metadata
                meta = dict(sample.metadata)
                
                # Support nested field paths (e.g., "labels.caption")
                field_parts = field.split(".")
                current = meta
                for part in field_parts[:-1]:
                    current = current.setdefault(part, {})
                current[field_parts[-1]] = final_caption
                
                # Add provenance
                meta.setdefault("provenance", []).append({
                    "step": self.name,
                    "provider": provider_alias,
                    "model": model,
                    "profile": profile,
                    "field": field,
                    "template": template,
                    "max_chars": max_chars,
                })
                
                yield Sample(
                    id=sample.id,
                    modality=sample.modality,
                    content=img,
                    metadata=meta
                )
            
            except Exception as e:
                # Log error but don't halt pipeline
                # User can add QC steps to filter samples with missing captions
                meta = dict(sample.metadata)
                meta.setdefault("errors", []).append({
                    "step": self.name,
                    "error": str(e),
                    "type": type(e).__name__
                })
                yield Sample(
                    id=sample.id,
                    modality=sample.modality,
                    content=img,
                    metadata=meta
                )


# Convenience aliases for common use cases
class LabelVisionToTextStableDiffusion(LabelVisionToText):
    """Preset for Stable Diffusion caption generation.
    
    Uses best practices for SD/SDXL training captions:
    - Concise, descriptive style
    - 220 char limit (well under CLIP's 77 token limit with safety margin)
    - Focus on visual elements relevant to text-to-image training
    
    Args:
        provider: Caption provider alias (default: "gemini")
        model: Model name for the provider (default: "gemini-2.5-flash-lite")
        template_override: Optional custom template
        max_tokens: Optional token cap
        overwrite: Whether to overwrite existing captions
        custom_prompt: Optional custom guidance prompt (overrides profile defaults)
        context_hint: Optional context about image type
    """
    
    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-2.5-flash-lite",
        template_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        overwrite: bool = False,
        custom_prompt: Optional[str] = None,
        context_hint: Optional[str] = None,
        name: str = "label.vision_to_text.stable_diffusion",
        **common_params
    ):
        super().__init__(
            provider=provider,
            model=model,
            profile="sdxl",
            field="labels.caption",
            template_override=template_override,
            max_tokens=max_tokens,
            overwrite=overwrite,
            custom_prompt=custom_prompt,
            context_hint=context_hint,
            name=name,
            **common_params
        )


class LabelVisionToTextSDXL(LabelVisionToText):
    """Preset for SDXL caption generation (alias for Stable Diffusion profile)."""
    
    def __init__(
        self,
        provider: str = "gemini",
        model: str = "gemini-2.5-flash-lite",
        template_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        overwrite: bool = False,
        custom_prompt: Optional[str] = None,
        context_hint: Optional[str] = None,
        name: str = "label.vision_to_text.sdxl",
        **common_params
    ):
        super().__init__(
            provider=provider,
            model=model,
            profile="sdxl",
            field="labels.caption",
            template_override=template_override,
            max_tokens=max_tokens,
            overwrite=overwrite,
            custom_prompt=custom_prompt,
            context_hint=context_hint,
            name=name,
            **common_params
        )

