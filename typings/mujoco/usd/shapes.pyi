from typing import Any

import mujoco
import numpy as np
from _typeshed import Incomplete

def get_triangle_uvs(
    vertices: np.ndarray, triangles: np.ndarray, texture_type: mujoco.mjtTexture | None
):
    """Returns UV coordinates for a given mesh."""

class TriangleMesh:
    """Store UV and geometry information for a primitive mesh.

    Attributes:
      vertices: A numpy array of vertices.
      triangles: A numpy array of triangles.
      triangle_uvs: A numpy array of UV coordinates.
    """

    vertices: Incomplete
    triangles: Incomplete
    triangle_uvs: Incomplete
    def __init__(
        self, vertices: np.ndarray, triangles: np.ndarray, triangle_uvs: np.ndarray
    ) -> None:
        """Creates a TriangleMesh object.

        Args:
          vertices: A numpy array of vertices.
          triangles: A numpy array of triangles.
          triangle_uvs: A numpy array of UV coordinates.
        """
    @classmethod
    def create_box(
        cls,
        width: float,
        height: float,
        depth: float,
        texture_type: mujoco.mjtTexture | None,
    ) -> TriangleMesh:
        """Creates a box."""
    @classmethod
    def create_sphere(
        cls, radius: float, texture_type: mujoco.mjtTexture | None, resolution: int
    ) -> TriangleMesh:
        """Creates a sphere."""
    @classmethod
    def create_hemisphere(
        cls, radius: float, texture_type: mujoco.mjtTexture | None, resolution: int
    ) -> TriangleMesh:
        """Creates a hemisphere."""
    @classmethod
    def create_cylinder(
        cls,
        radius: float,
        height: float,
        texture_type: mujoco.mjtTexture | None,
        resolution: int,
    ) -> TriangleMesh:
        """Creates a cylinder."""
    def translate(self, translation: np.ndarray) -> None: ...
    def rotate(self, rotation: np.ndarray, center: tuple[float, ...]) -> None: ...
    def scale(self, scale: np.ndarray) -> None: ...
    def get_center(self): ...
    def __add__(self, other): ...

def decouple_config(config: dict[str, Any]):
    """Breaks a shape config into is subcomponent shapes."""

def mesh_config_generator(
    name: str, geom_type: int | mujoco.mjtGeom, size: np.ndarray, decouple: bool = False
):
    """Creates a config for a particular mesh."""

def mesh_factory(
    mesh_config: dict[str, Any],
    texture_type: mujoco.mjtTexture | None,
    resolution: int = 100,
):
    """Generates a mesh given a config consisting of shapes."""
