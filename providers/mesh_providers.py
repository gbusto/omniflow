"""Mesh rendering providers."""

from typing import Any, List, Tuple, Optional
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from ..provider_registry import ProviderBase
from ..utils.blender import resolve_blender_path


class ProviderBlender(ProviderBase):
    """Blender-based mesh rendering provider.
    
    Renders 3D meshes using headless Blender with custom Python script.
    Supports GLB/GLTF formats with configurable camera views.
    
    Requires:
        - Blender 3.0+ installed
        - BLENDER_PATH environment variable (optional, auto-detects otherwise)
    """
    
    def __init__(self):
        super().__init__(
            alias="blender",
            kind="mesh_render",
            capabilities={"render"}
        )
    
    def preflight(self) -> None:
        """Validate Blender is available and temp I/O works."""
        try:
            blender_path = resolve_blender_path()
            if not blender_path or not Path(blender_path).exists():
                raise RuntimeError(
                    "Blender executable not found. Set BLENDER_PATH or install Blender to default location."
                )
            # Temp dir write/delete sentinel
            with tempfile.TemporaryDirectory(prefix="omniflow_blender_pf_") as td:
                p = Path(td) / ".omniflow_pf"
                p.write_text("ok")
                p.unlink(missing_ok=True)
        except Exception as e:
            raise RuntimeError(f"Blender preflight check failed: {e}") from e
    
    def render(
        self,
        mesh: Any,
        views: List[Tuple[float, float]],
        fov_degrees: float,
        size_px: int,
        bg: Optional[str],
        verbose: bool = False
    ) -> List[Tuple[str, Any]]:
        """Render a mesh from multiple viewpoints using Blender.
        
        Args:
            mesh: File path to .glb or .gltf mesh
            views: List of (elevation, azimuth) tuples in degrees
            fov_degrees: Camera field of view in degrees
            size_px: Output image size in pixels
            bg: Background color (hex) or None for transparent
            verbose: Whether to print Blender output
            
        Returns:
            List of (image_id, PIL.Image) tuples
            
        Raises:
            ValueError: If mesh is not a file path
            FileNotFoundError: If mesh file doesn't exist
            RuntimeError: If Blender rendering fails
        """
        blender_bin = resolve_blender_path()

        # Extract elevation and azimuth lists
        elevations = [float(e) for (e, _a) in views]
        azimuths = [float(a) for (_e, a) in views]

        results: List[Tuple[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="omniflow_blender_") as tmpdir:
            out_dir = Path(tmpdir)

            # Determine model path (accept Trimesh or path)
            model_path: Optional[str]
            is_trimesh = False
            try:
                import trimesh as _trimesh
                is_trimesh = isinstance(mesh, _trimesh.Trimesh)
            except Exception:
                is_trimesh = False

            if is_trimesh:
                temp_glb = out_dir / "input.glb"
                try:
                    mesh.export(str(temp_glb))
                except Exception as e:
                    raise RuntimeError(f"Failed to export temporary GLB for Blender: {e}") from e
                model_path = str(temp_glb)
            else:
                if not isinstance(mesh, (str, os.PathLike)):
                    raise ValueError("BlenderProvider expects mesh to be a file path or a trimesh.Trimesh")
                model_path = os.fspath(mesh)
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"Mesh file not found: {model_path}")

            # Locate Blender helper script
            script_path = Path(__file__).resolve().parents[1] / "blender_scripts" / "render_as_is.py"
            if not script_path.exists():
                raise FileNotFoundError(f"Blender helper script not found: {script_path}")

            # Build Blender command
            cmd = [
                str(blender_bin),
                "--background",
                "--python", str(script_path),
                "--",
                "--model", model_path,
                "--output", str(out_dir),
                "--res", str(int(size_px)),
                "--fov", str(float(fov_degrees)),
                "--azimuth-angles", *[str(int(a)) for a in azimuths],
                "--elevation-angles", *[str(int(e)) for e in elevations],
            ]

            if bg is None:
                cmd.append("--transparent")

            # Execute Blender
            if verbose:
                print("[ProviderBlender] Running:", " ".join(shlex.quote(part) for part in cmd))
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if verbose:
                print("[ProviderBlender] STDOUT:\n" + proc.stdout)
                print("[ProviderBlender] STDERR:\n" + proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Blender render failed (exit {proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            # Collect rendered images
            for img_path in sorted(out_dir.glob("render_*.png")):
                image_id = img_path.stem
                try:
                    from PIL import Image
                except ImportError as e:
                    raise RuntimeError("Pillow (PIL) is required to load rendered images") from e
                img = Image.open(str(img_path)).convert("RGBA" if bg is None else "RGB")
                results.append((image_id, img))

        return results

