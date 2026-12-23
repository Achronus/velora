import os
import pathlib
from collections.abc import Callable as Callable
from typing import Any

import mujoco
from mujoco.sysid._src import model_modifier as model_modifier
from mujoco.sysid._src import parameter as parameter
from mujoco.sysid._src.plotting import render_rollout as render_rollout
from mujoco.sysid._src.trajectory import SystemTrajectory as SystemTrajectory
from mujoco.sysid.report.sections.base import ReportSection as ReportSection

def spec_apply(spec, attrs, values) -> None: ...
def generate_video_from_trajectories(
    initial_params: parameter.ParameterDict,
    opt_params: parameter.ParameterDict,
    _build_model: Callable[[parameter.ParameterDict, mujoco.MjSpec], mujoco.MjModel],
    trajectories: list[SystemTrajectory],
    model_spec: mujoco.MjSpec,
    output_filepath: os.PathLike[str],
    render_initial: bool = True,
    render_nominal: bool = True,
    render_opt: bool = True,
    height: int = 480,
    width: int = 640,
    fovy: float = 60,
    camera: str | int = -1,
    fps: int = 60,
) -> pathlib.Path:
    """Render trajectories and concatenate into a single video.

    Each trajectory is rendered with initial/nominal/optimized parameters
    overlaid, then all frames are concatenated.

    Args:
      initial_params: Initial parameter values.
      opt_params: Optimized parameter values.
      _build_model: Callable to build a model from parameters and spec.
      trajectories: List of trajectories to render.
      model_spec: MuJoCo model specification.
      output_filepath: Path to save the output video.
      render_initial: Whether to render with initial parameters.
      render_nominal: Whether to render with nominal parameters.
      render_opt: Whether to render with optimized parameters.
      height: Frame height in pixels.
      width: Frame width in pixels.
      fovy: Vertical field of view in degrees.
      camera: Camera index or name.
      fps: Frames per second.

    Returns:
      Path to the saved video file.
    """

class VideoPlayer(ReportSection):
    """A report section to embed and display a video file."""
    def __init__(
        self,
        title: str,
        video_filepath: pathlib.Path,
        anchor: str = "",
        width: int | str = 800,
        height: int | None = 450,
        autoplay: bool = False,
        controls: bool = True,
        muted: bool = False,
        loop: bool = True,
        caption: str = "<b>Legend:</b> <span class='color-initial'>Initial</span>, <span class='color-nominal'>Nominal</span>, <span class='color-optimized'>Optimized</span>",
        collapsible: bool = True,
    ) -> None: ...
    @property
    def title(self) -> str: ...
    @property
    def anchor(self) -> str: ...
    @property
    def template_filename(self) -> str:
        """Tells the builder to look for 'video.html'."""
    def header_includes(self) -> set[str]: ...
    def get_context(self) -> dict[str, Any]:
        """Returns the data needed to render the video player in the template."""
