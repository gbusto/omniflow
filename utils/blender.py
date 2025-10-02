import os
import platform
import shutil
import glob
from typing import Optional


def _is_executable_file(path: str) -> bool:
	return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def resolve_blender_path(env_var: str = "BLENDER_PATH") -> str:
	"""
	Resolve the Blender executable path using the following precedence:
	1) Explicit environment variable BLENDER_PATH
	2) System PATH via shutil.which("blender")
	3) OS-specific default locations (macOS, Windows)

	Args:
		env_var: Name of the environment variable to check for a Blender path

	Returns:
		Absolute path to the Blender executable

	Raises:
		FileNotFoundError: If Blender executable could not be located
	"""
	# 1) Environment variable override
	candidate = os.environ.get(env_var)
	if candidate and _is_executable_file(candidate):
		return os.path.abspath(candidate)

	# 2) PATH lookup
	candidate = shutil.which("blender")
	if candidate and _is_executable_file(candidate):
		return os.path.abspath(candidate)

	# 3) OS-specific defaults
	system = platform.system().lower()
	if system == "darwin":
		mac_candidates = [
			"/Applications/Blender.app/Contents/MacOS/Blender",
			# Homebrew Cask symlink (sometimes exists)
			"/usr/local/bin/blender",
			"/opt/homebrew/bin/blender",
		]
		for path in mac_candidates:
			if _is_executable_file(path):
				return path
	elif system == "windows":
		# Common install locations under Program Files (check all versions)
		win_patterns = [
			os.path.join(os.environ.get("ProgramFiles", r"C:\\Program Files"), "Blender Foundation", "Blender*", "blender.exe"),
			os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\\Program Files (x86)"), "Blender Foundation", "Blender*", "blender.exe"),
		]
		for pattern in win_patterns:
			for path in glob.glob(pattern):
				if _is_executable_file(path):
					return path
	else:
		# Linux and others: try common locations as a last resort
		linux_candidates = [
			"/usr/bin/blender",
			"/usr/local/bin/blender",
		]
		for path in linux_candidates:
			if _is_executable_file(path):
				return path

	raise FileNotFoundError(
		"Blender executable not found. Set BLENDER_PATH, ensure Blender is on PATH, or install Blender."
	)
