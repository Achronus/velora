import collections.abc
import typing

import mujoco._render_filament
import mujoco._structs

__all__: list[str] = ["BatchedModelScene", "ImguiBridge", "render_to_pixels"]

class ImguiBridge:
    def __init__(
        self, ctx: mujoco._render_filament.Context, scene: mujoco._render_filament.Scene
    ) -> None: ...
    def update(self) -> None: ...
    def upload_image(
        self,
        tex_id: typing.SupportsInt | typing.SupportsIndex,
        img: str | bytes,
        width: typing.SupportsInt | typing.SupportsIndex,
        height: typing.SupportsInt | typing.SupportsIndex,
        bpp: typing.SupportsInt | typing.SupportsIndex,
    ) -> int: ...

class BatchedModelScene:
    def __init__(
        self,
        ctx: mujoco._render_filament.Context,
        scene: mujoco._render_filament.Scene,
        model: mujoco._structs.MjModel,
        draw_labels: bool | int = False,
    ) -> None: ...
    def get_headlight_intensity(self) -> float: ...
    def sync(
        self,
        width: typing.SupportsInt | typing.SupportsIndex,
        height: typing.SupportsInt | typing.SupportsIndex,
        model: mujoco._structs.MjModel,
        data: mujoco._structs.MjData,
        perturb: mujoco._structs.MjvPerturb,
        camera: mujoco._structs.MjvCamera,
        vis_options: mujoco._structs.MjvOption,
        extra_geoms: collections.abc.Iterable = (),
        batch: typing.Any | None = None,
    ) -> None: ...

def render_to_pixels(arg0: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
