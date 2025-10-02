from typing import Any, List, Tuple


class ScreenshotProvider:
    """Interface for 3D→2D screenshot providers.

    Implementations should render input meshes from requested views and
    return a list of (image_id, image_obj) results. The image_obj is typically
    a PIL.Image, but the step using the provider decides how to persist/use it.
    """

    name: str = "abstract"

    def render(
        self,
        mesh: Any,
        views: List[tuple],
        fov_degrees: float,
        size_px: int,
        bg: str | None,
        verbose: bool = False,
    ) -> List[Tuple[str, Any]]:
        raise NotImplementedError


