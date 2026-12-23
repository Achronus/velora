"""
Exports GLContext for MuJoCo Python bindings.
"""

import ctypes as ctypes
import os as os
import platform as platform

# The backend is chosen at runtime (MUJOCO_GL); all of them share this interface.
from mujoco.glfw import GLContext as GLContext

__all__: list[str] = ["GLContext", "ctypes", "os", "platform"]

_MUJOCO_GL: str
_SYSTEM: str
_VALID_MUJOCO_GL: tuple[str, ...]
