"""
MuJoCo web viewer state payload serialization
"""

import collections.abc
import typing

import mujoco._structs

__all__: list[str] = [
    "ClientCameraMessage",
    "MAX_EXTRA_GEOMS",
    "TAG_BATCH_STATES",
    "ViewerInputState",
    "max_state_payload_size",
    "pack_batch_model_fields",
    "pack_batch_states",
    "parse_client_camera",
    "parse_model_bundle",
    "serialize_client_camera",
    "serialize_model_bundle",
    "serialize_state_payload",
]

class ViewerInputState:
    def __init__(
        self,
        *,
        mouse_focus: bool | int = False,
        camera_index: typing.SupportsInt | typing.SupportsIndex = 0,
        keyboard_focus: bool | int = False,
        camera_generation: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    @property
    def camera_generation(self) -> int: ...
    @camera_generation.setter
    def camera_generation(
        self, arg0: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def camera_index(self) -> int: ...
    @camera_index.setter
    def camera_index(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def keyboard_focus(self) -> int: ...
    @keyboard_focus.setter
    def keyboard_focus(
        self, arg0: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def mouse_focus(self) -> int: ...
    @mouse_focus.setter
    def mouse_focus(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class ClientCameraMessage:
    @property
    def azimuth(self) -> float: ...
    @property
    def distance(self) -> float: ...
    @property
    def elevation(self) -> float: ...
    @property
    def fixedcamid(self) -> int: ...
    @property
    def generation(self) -> int: ...
    @property
    def lookat(self) -> tuple[float, float, float]: ...
    @property
    def orthographic(self) -> int: ...
    @property
    def trackbodyid(self) -> int: ...
    @property
    def type(self) -> int: ...

def max_state_payload_size(arg0: typing.SupportsInt | typing.SupportsIndex) -> int: ...
def pack_batch_model_fields(view: typing.Any, model: mujoco._structs.MjModel) -> bytes:
    """
    Packs a batch.BatchView's per-simulation model fields into the payload served at /model?batch_fields.
    """

def pack_batch_states(view: typing.Any, model: mujoco._structs.MjModel) -> bytes:
    """
    Packs a batch.BatchView's poses, layout and status into the TAG_BATCH_STATES block of a state payload.
    """

def parse_client_camera(message: bytes) -> ClientCameraMessage | None: ...
def parse_model_bundle(arg0: bytes) -> tuple: ...
def serialize_client_camera(
    camera: mujoco._structs.MjvCamera,
    generation: typing.SupportsInt | typing.SupportsIndex,
) -> bytes: ...
def serialize_model_bundle(arg0: mujoco._structs.MjModel) -> bytes: ...
def serialize_state_payload(
    model_crc32: typing.SupportsInt | typing.SupportsIndex,
    physics_spec: typing.SupportsInt | typing.SupportsIndex,
    physics_state: bytes,
    camera: mujoco._structs.MjvCamera,
    perturb: mujoco._structs.MjvPerturb,
    vis_options: mujoco._structs.MjvOption,
    model: mujoco._structs.MjModel,
    render_flags: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
    extra_geoms: collections.abc.Iterable,
    viewer_input: ViewerInputState,
    extra_blocks: collections.abc.Sequence[
        tuple[typing.SupportsInt | typing.SupportsIndex, bytes]
    ] = [],
) -> bytes: ...

MAX_EXTRA_GEOMS: int = 1024
TAG_BATCH_STATES: int = 5
