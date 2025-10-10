"""AI model providers for caption generation."""

from typing import Any, Optional
import os

from ..provider_registry import ProviderBase

# Import DSPy if available
try:
    import dspy
except ImportError:
    dspy = None


class ProviderGemini(ProviderBase):
    """Google Gemini vision-language model provider for caption generation.
    
    Supports models: gemini-2.5-flash-lite, gemini-1.5-pro, etc.
    
    Requires:
        - dspy-ai package installed
        - GEMINI_API_KEY environment variable set
    """
    
    def __init__(self):
        super().__init__(
            alias="gemini",
            kind="model",
            capabilities={"caption"}
        )
    
    def preflight(self) -> None:
        """Validate DSPy and Gemini API key are available."""
        if dspy is None:
            raise RuntimeError(
                "dspy-ai package required for ProviderGemini. Install: pip install dspy-ai"
            )
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY environment variable required for ProviderGemini. "
                "Get an API key at https://aistudio.google.com/app/apikey"
            )
    
    def caption(
        self,
        image: Any,
        model: str,
        guidance: str,
        max_tokens: Optional[int] = None
    ) -> str:
        """Generate an image caption using Gemini.
        
        Args:
            image: PIL Image to caption
            model: Gemini model name (e.g., "gemini-2.5-flash-lite")
            guidance: System prompt/guidance for caption generation
            max_tokens: Optional max tokens (Gemini uses this as a soft limit)
            
        Returns:
            Generated caption text
            
        Raises:
            RuntimeError: If DSPy or API key not available
        """
        if dspy is None:
            raise RuntimeError("dspy-ai package required")
        
        # Define DSPy signature for captioning
        class ImageCaptioner(dspy.Signature):
            image: dspy.Image = dspy.InputField(desc="The image to caption")
            guidance = dspy.InputField(desc="Instructions and style guidance for caption generation")
            caption = dspy.OutputField(desc="A descriptive caption for the image")
        
        # Configure DSPy language model
        lm_config = {"model": f"gemini/{model}"}
        if max_tokens:
            lm_config["max_tokens"] = max_tokens
        
        lm = dspy.LM(**lm_config)
        captioner = dspy.ChainOfThought(ImageCaptioner)
        
        # Convert PIL image to DSPy image
        dspy_image = dspy.Image(image)
        
        # Generate caption
        with dspy.context(lm=lm):
            result = captioner(image=dspy_image, guidance=guidance)
        
        return result.caption.strip()


class ProviderOpenAI(ProviderBase):
    """OpenAI GPT-4 vision model provider for caption generation.
    
    Supports models: gpt-4o, gpt-4o-mini, gpt-4.1-nano, etc.
    
    Requires:
        - dspy-ai package installed
        - OPENAI_API_KEY environment variable set
    """
    
    def __init__(self):
        super().__init__(
            alias="openai",
            kind="model",
            capabilities={"caption"}
        )
    
    def preflight(self) -> None:
        """Validate DSPy and OpenAI API key are available."""
        if dspy is None:
            raise RuntimeError(
                "dspy-ai package required for ProviderOpenAI. Install: pip install dspy-ai"
            )
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable required for ProviderOpenAI. "
                "Get an API key at https://platform.openai.com/api-keys"
            )
    
    def caption(
        self,
        image: Any,
        model: str,
        guidance: str,
        max_tokens: Optional[int] = None
    ) -> str:
        """Generate an image caption using OpenAI GPT-4 Vision.
        
        Args:
            image: PIL Image to caption
            model: OpenAI model name (e.g., "gpt-4o-mini")
            guidance: System prompt/guidance for caption generation
            max_tokens: Optional max tokens for generation
            
        Returns:
            Generated caption text
            
        Raises:
            RuntimeError: If DSPy or API key not available
        """
        if dspy is None:
            raise RuntimeError("dspy-ai package required")
        
        # Define DSPy signature for captioning
        class ImageCaptioner(dspy.Signature):
            image: dspy.Image = dspy.InputField(desc="The image to caption")
            guidance = dspy.InputField(desc="Instructions and style guidance for caption generation")
            caption = dspy.OutputField(desc="A descriptive caption for the image")
        
        # Configure DSPy language model
        lm_config = {"model": f"openai/{model}"}
        if max_tokens:
            lm_config["max_tokens"] = max_tokens
        
        lm = dspy.LM(**lm_config)
        captioner = dspy.ChainOfThought(ImageCaptioner)
        
        # Convert PIL image to DSPy image
        dspy_image = dspy.Image(image)
        
        # Generate caption
        with dspy.context(lm=lm):
            result = captioner(image=dspy_image, guidance=guidance)
        
        return result.caption.strip()

