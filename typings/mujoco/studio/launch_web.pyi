from collections.abc import Iterable
from typing import Any

import mujoco
from mujoco.studio import endpoints as endpoints
from mujoco.studio import launch_thread as launch_thread
from mujoco.studio import messages as messages
from mujoco.studio import plugin as plugin
from mujoco.studio import viewer_handle as viewer_handle
from mujoco.studio import viewer_protocol as viewer_protocol

def run_web_viewer(
    config: viewer_protocol.ViewerConfig,
    endpoint: endpoints.ViewerEndpoint,
    plugins: list[Any] | None = None,
) -> None:
    """Creates a WebViewer and runs the viewer loop.

    Args:
      config: Configuration specifying the viewer settings.
      endpoint: Endpoint for communicating with the simulation side.
      plugins: Optional list of viewer-side plugin instances.
    """

def launch(
    config: viewer_protocol.ViewerConfig | None = None,
    *,
    plugins: Iterable[plugin.Plugin] | None = None,
) -> viewer_handle.ViewerHandle:
    """Launches the WebViewer in a daemon thread without blocking.

    This target does not depend on Filament or desktop windowing, making it
    safe for headless environments, containers, and remote clusters.

    Args:
      config: Optional ViewerConfig (defaults to ViewerConfig(gfx='web')).
      plugins: Optional viewer and sim plugins.

    Returns:
      A ViewerHandle for interacting with the viewer.
    """

def run(
    config: viewer_protocol.ViewerConfig | None = None,
    *,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    model_path: str | None = None,
    plugins: Iterable[plugin.Plugin] | None = None,
) -> None:
    """Launches the WebViewer and runs the blocking simulation sync loop.

    Args:
      config: Optional ViewerConfig (defaults to ViewerConfig(gfx='web')).
      model: An already compiled model to show; exclusive with ``model_path``.
      data: The data for ``model``; a fresh one is created when None.
      model_path: A model file (XML, URDF, MJB or MJZ) to load on startup.
      plugins: Optional viewer and sim plugins.

    Raises:
      ValueError: If both ``model`` and ``model_path`` are given.
    """
