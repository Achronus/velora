import abc
from typing import Any, Sequence

import mujoco
import numpy as np
from _typeshed import Incomplete
from pxr import Usd as Usd  # type: ignore

class USDObject(abc.ABC, metaclass=abc.ABCMeta):
    """Abstract interface for all USD objects including meshes and primitives.

    Subclasses must implement:

    * `_get_uv_geometry(self)`: gets the nessecary UV information to
       wrap a texture around an object in USD. Each subclass implements
       their own method to getting UV information as different objects
       are contructed in different ways.

    * `_get_mesh_geometry(self)`: gets the mesh geometry of an object
       in the scene.
    """

    stage: Incomplete
    model: Incomplete
    geom: Incomplete
    obj_name: Incomplete
    rgba: Incomplete
    geom_textures: Incomplete
    xform_path: Incomplete
    usd_xform: Incomplete
    transform_op: Incomplete
    scale_op: Incomplete
    last_visible_frame: int
    def __init__(
        self,
        stage: Usd.Stage,
        model: mujoco.MjModel,
        geom: mujoco.MjvGeom,
        obj_name: str,
        rgba: np.ndarray = ...,
        geom_textures: Sequence[tuple[str, mujoco.mjtTexture] | None] = (),
    ) -> None: ...
    def attach_image_material(self, usd_mesh) -> None:
        """Attaches an image texture to a material for a USD object."""
    def attach_solid_material(self, usd_mesh) -> None:
        """Attaches an solid texture to a material for a USD object."""
    def update(
        self,
        pos: np.ndarray,
        mat: np.ndarray,
        visible: bool,
        frame: int,
        scale: np.ndarray | None = None,
    ) -> None:
        """Updates the position and orientation of an object."""
    def update_visibility(self, visible: bool, frame: int) -> None:
        """Updates the visibility of an object in a scene for a given frame."""
    def update_scale(self, scale: np.ndarray, frame: int) -> None:
        """Updates the scale of an object in the scene for a given frame."""

class USDMesh(USDObject):
    """Class that handles predefined meshes in the USD scene."""

    dataid: Incomplete
    usd_mesh: Incomplete
    usd_prim: Incomplete
    texcoords: Incomplete
    def __init__(
        self,
        stage: Usd.Stage,
        model: mujoco.MjModel,
        geom: mujoco.MjvGeom,
        obj_name: str,
        dataid: int,
        rgba: np.ndarray = ...,
        geom_textures: Sequence[tuple[str, mujoco.mjtTexture] | None] = (),
    ) -> None: ...

class USDPrimitiveMesh(USDObject):
    """Class to handle primitive shapes in the USD scene."""

    mesh_config: Incomplete
    prim_mesh: Incomplete
    usd_mesh: Incomplete
    usd_prim: Incomplete
    texcoords: Incomplete
    def __init__(
        self,
        mesh_config: dict[Any, Any],
        stage: Usd.Stage,
        model: mujoco.MjModel,
        geom: mujoco.MjvGeom,
        obj_name: str,
        rgba: np.ndarray = ...,
        geom_textures: Sequence[tuple[str, mujoco.mjtTexture] | None] = (),
    ) -> None: ...
    def generate_primitive_mesh(self):
        """Generates the mesh for the primitive USD object."""

class USDTendon(USDObject):
    """Class to handle tendons in the USD scene."""

    mesh_config: Incomplete
    tendon_parts: Incomplete
    usd_refs: Incomplete
    texcoords: Incomplete
    def __init__(
        self,
        mesh_config: dict[Any, Any],
        stage: Usd.Stage,
        model: mujoco.MjModel,
        geom: mujoco.MjvGeom,
        obj_name: str,
        rgba: np.ndarray = ...,
        geom_textures: Sequence[tuple[str, mujoco.mjtTexture] | None] = (),
    ) -> None: ...
    def generate_primitive_mesh(self):
        """Generates the tendon mesh using primitives."""
    def update(
        self,
        pos: np.ndarray,
        mat: np.ndarray,
        visible: bool,
        frame: int,
        scale: np.ndarray | None = None,
    ) -> None:
        """Updates the position and orientation of an object in the scene."""
    def update_scale(self, scale: np.ndarray, frame: int) -> None:
        """Updates the scale of the tendon."""
