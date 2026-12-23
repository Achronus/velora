import contextlib
import queue
import types
import typing
from collections.abc import Callable

import mujoco
import numpy as np
from mujoco import _simulate

_Int: typing.TypeAlias = typing.SupportsInt | typing.SupportsIndex
_Figure: typing.TypeAlias = tuple[mujoco.MjrRect, mujoco.MjvFigure]
_Text: typing.TypeAlias = tuple[_Int | None, _Int | None, str | None, str | None]
_Image: typing.TypeAlias = tuple[mujoco.MjrRect, np.ndarray]

CallbackType: typing.TypeAlias = Callable[[mujoco.MjModel, mujoco.MjData], None]
LoaderType: typing.TypeAlias = Callable[[], tuple[mujoco.MjModel, mujoco.MjData]]
KeyCallbackType: typing.TypeAlias = Callable[[int], None]

PERCENT_REALTIME: tuple[float, ...]
MAX_SYNC_MISALIGN: float
SIM_REFRESH_FRACTION: float

class Handle:
    """
    A handle for interacting with a MuJoCo viewer.
    """
    def __init__(
        self,
        sim: _simulate.Simulate,
        cam: mujoco.MjvCamera,
        opt: mujoco.MjvOption,
        pert: mujoco.MjvPerturb,
        user_scn: mujoco.MjvScene | None,
    ) -> None: ...
    def __enter__(self) -> typing.Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None: ...
    @property
    def cam(self) -> mujoco.MjvCamera: ...
    @property
    def opt(self) -> mujoco.MjvOption: ...
    @property
    def perturb(self) -> mujoco.MjvPerturb: ...
    # The four properties below can be None: `user_scn` for a viewer that was not
    # opened with `launch_passive`, the others once the window has closed. `| Any`
    # avoids forcing a None check on every access.
    @property
    def user_scn(self) -> mujoco.MjvScene | typing.Any: ...
    @property
    def m(self) -> mujoco.MjModel | typing.Any: ...
    @property
    def d(self) -> mujoco.MjData | typing.Any: ...
    @property
    def viewport(self) -> mujoco.MjrRect | typing.Any: ...
    def set_figures(self, viewports_figures: _Figure | list[_Figure]) -> None:
        """
        Overlay figures on the viewer.

        Args:
          viewports_figures: Single tuple or list of tuples of (viewport, figure)
            viewport: Rectangle defining position and size of the figure
            figure: MjvFigure object containing the figure data to display
        """
    def clear_figures(self) -> None: ...
    def set_texts(self, texts: _Text | list[_Text]) -> None:
        """
        Overlay text on the viewer.

        Args:
          texts: Single tuple or list of tuples of (font, gridpos, text1, text2)
            font: Font style from mujoco.mjtFontScale
            gridpos: Position of text box from mujoco.mjtGridPos
            text1: Left text column, defaults to empty string if None
            text2: Right text column, defaults to empty string if None
        """
    def clear_texts(self) -> None: ...
    def set_images(self, viewports_images: _Image | list[_Image]) -> None:
        """
        Overlay images on the viewer.

        Args:
          viewports_images: Single tuple or list of tuples of (viewport, image)
            viewport: Rectangle defining position and size of the image
            image: RGB image with shape (height, width, 3)
        """
    def clear_images(self) -> None: ...
    def close(self) -> None: ...
    def is_running(self) -> bool: ...
    def lock(self) -> contextlib.AbstractContextManager[None]: ...
    def sync(self, state_only: bool = False) -> None: ...
    def update_hfield(self, hfieldid: int) -> None: ...
    def update_mesh(self, meshid: int) -> None: ...
    def update_texture(self, texid: int) -> None: ...

class _MjPythonBase:
    def launch_on_ui_thread(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        handle_return: queue.Queue[Handle] | None,
        key_callback: KeyCallbackType | None,
    ) -> None: ...

def launch(
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    *,
    loader: LoaderType | None = None,
    show_left_ui: bool = True,
    show_right_ui: bool = True,
) -> None:
    """
    Launches the Simulate GUI.
    """

def launch_from_path(path: str) -> None:
    """
    Launches the Simulate GUI from file path.
    """

def launch_passive(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    key_callback: KeyCallbackType | None = None,
    show_left_ui: bool = True,
    show_right_ui: bool = True,
) -> Handle:
    """
    Launches a passive Simulate GUI without blocking the running thread.
    """
