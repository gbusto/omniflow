from typing import Any, List, Tuple
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from .screenshot import ScreenshotProvider
from omniflow.utils.blender import resolve_blender_path


class BlenderProvider(ScreenshotProvider):
    name = "blender"

    def render(
        self,
        mesh: Any,
        views: List[tuple],
        fov_degrees: float,
        size_px: int,
        bg: str | None,
        verbose: bool = False,
    ) -> List[Tuple[str, Any]]:
        blender_bin = resolve_blender_path()

        # Determine model path (for now require file path input)
        if not isinstance(mesh, (str, os.PathLike)):
            raise ValueError("BlenderProvider expects mesh to be a file path to a .glb or .gltf")
        model_path = os.fspath(mesh)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Mesh file not found: {model_path}")

        # views are (elevation, azimuth); normalize to two lists
        elevations = [float(e) for (e, _a) in views]
        azimuths = [float(a) for (_e, a) in views]

        results: List[Tuple[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="omniflow_blender_") as tmpdir:
            out_dir = Path(tmpdir)

            # Compose Blender call
            script_path = Path(__file__).resolve().parents[1] / "blender_scripts" / "render_as_is.py"
            if not script_path.exists():
                raise FileNotFoundError(f"Blender helper script not found: {script_path}")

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

            # Map bg=None to transparent; otherwise opaque (we'll post-process in image steps)
            if bg is None:
                cmd.append("--transparent")

            # Run subprocess
            if verbose:
                print("[BlenderProvider] Running:", " ".join(shlex.quote(part) for part in cmd))
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if verbose:
                print("[BlenderProvider] STDOUT:\n" + proc.stdout)
                print("[BlenderProvider] STDERR:\n" + proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Blender render failed (exit {proc.returncode}).\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            # Collect images
            for img_path in sorted(out_dir.glob("render_*.png")):
                image_id = img_path.stem  # e.g., render_a045_e+15
                # Defer PIL import until needed
                try:
                    from PIL import Image  # type: ignore
                except Exception as e:
                    raise RuntimeError("Pillow (PIL) is required to load rendered images") from e
                img = Image.open(str(img_path)).convert("RGBA" if bg is None else "RGB")
                results.append((image_id, img))

        return results


