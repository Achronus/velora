import dataclasses

import mujoco
import numpy as np
from _typeshed import Incomplete
from mujoco.studio import batch_fields as batch_fields
from mujoco.studio import messages as messages
from mujoco.studio import sim as studio_sim
from mujoco.studio import ux as ux
from mujoco.studio.sim import OthersVisibility as OthersVisibility

@dataclasses.dataclass
class BatchLayout:
    """How the simulations are laid out in the scene.

    Attributes:
      spacing: Grid cell size in meters when positive; `0` draws all simulations
        at the origin; negative or NaN (the default) picks `2 *
        model.stat.extent`.
      columns: Grid columns; `0` picks `ceil(sqrt(nsim))`.
      others_visibility: Whether non-active simulations are hidden, visible, or
        drawn transparent (`mjVIS_TRANSPARENT`, with the model's `vis.map.alpha`).
      others_decorated: Draw visual decorations (contacts, frames, labels, ...) on
        the other simulations as well as the active one.
    """

    spacing: float = ...
    columns: int = ...
    others_visibility: studio_sim.OthersVisibility = ...
    others_decorated: bool = ...

@dataclasses.dataclass
class BatchView:
    """One frame's input to `BatchedModelScene`; see its C++ `BatchView`.

    Attributes:
      nsim: Number of simulations in this view; rows and offsets are `0..nsim-1`.
      active_sim: Local row index of the sim held by the viewer's own `(model,
        data)`, or `-1` if `(model, data)` is separate.
      offsets: `(nsim, 3)` float32, row-major contiguous.
      state_sig: mjtState signature of each row of `states`.
      states: `(nsim, mj_stateSize(model, state_sig))` float64, row-major
        contiguous.
      model_fields: Field name to row-major contiguous `(nsim, ...)` array.
      fields_seq: Increments whenever `model_fields` changes.
      others_visibility: See `BatchLayout`.
      others_decorated: See `BatchLayout`.
      status: Optional `(nsim,)` int32 `mjtWarning` per row (0 = ok).
    """

    nsim: int
    active_sim: int
    offsets: np.ndarray
    state_sig: int
    states: np.ndarray
    model_fields: dict[str, np.ndarray]
    fields_seq: int
    others_visibility: studio_sim.OthersVisibility = ...
    others_decorated: bool = ...
    status: np.ndarray | None = ...

class Batch:
    """The viewer's mirror of the simulations of a batch, see module doc."""

    layout: BatchLayout
    nsim: int
    active_sim: int | None
    def __init__(self) -> None: ...
    def reset(self) -> None:
        """Forgets the batched simulations, e.g. when the model changes."""
    @property
    def shown_nsim(self) -> int:
        """How many simulations the viewer asks the sim side to show."""
    @shown_nsim.setter
    def shown_nsim(self, value: int) -> None: ...
    @property
    def nstates(self) -> int:
        """Number of simulations the viewer currently has poses for."""
    @property
    def enabled(self) -> bool:
        """Whether there are batched simulations to draw beyond `(model, data)`."""
    def shown_ids(self) -> np.ndarray:
        """Returns the global simulation indices the viewer asks the sim to show.

        May differ from the latest received snapshot for one frame while a selection
        change is in flight.

        Returns:
          A 1-D int64 array of global simulation indices.
        """
    def shown_ids_csv(self) -> str:
        """Returns `shown_ids()` formatted as a comma-separated string."""
    def set_shown_ids_csv(
        self, text: str, model: mujoco.MjModel, data: mujoco.MjData
    ) -> bool:
        """Sets an explicit (possibly non-contiguous) list of sim IDs to show.

        Parses a comma-separated list of simulation indices, updates `shown_nsim` to
        the parsed length, and activates the first parsed ID if `active_sim` is not
        in the new list.

        Args:
          text: Comma-separated simulation indices (e.g. `"0, 3, 7"`).
          model: Viewer model, used if `active_sim` changes.
          data: Viewer data, posed if `active_sim` changes.

        Returns:
          True if the shown IDs were updated; False if `text` had no valid indices.
        """
    def failed_sims(self) -> list[tuple[int, int]]:
        """Returns `[(sim_id, warning_code), ...]` for sims with status != 0."""
    def apply_snapshot(
        self, event: messages.StateSnapshot, model: mujoco.MjModel, data: mujoco.MjData
    ) -> bool:
        """Applies a `StateSnapshot` carrying a `BatchStates` payload.

        Both the batch rows and `event.state` are applied atomically. While a
        viewer-side `set_active_sim` awaits the sim side's confirmation
        (`event.batch.seq < self._select_seq`), `event.state` still holds the
        previous active sim, so `data` is posed from the newly selected sim's row
        in `event.batch` instead.

        Args:
          event: The incoming `StateSnapshot`.
          model: The viewer's model.
          data: The viewer's data.

        Returns:
          True if `event` carried a valid batch (and `data` was updated); False if
          `event` had no batch or its row size did not match `model`.
        """
    def apply_model_fields(
        self,
        event: messages.BatchModelFieldsSnapshot,
        model: mujoco.MjModel,
        data: mujoco.MjData,
    ) -> None:
        """Takes the per-sim model fields from a snapshot; no-op if unchanged.

        A field is kept if its name is in `batch_fields.SUPPORTED_MODEL_FIELDS` and
        its rows have the shape of the model's array of that name; others are
        dropped with a warning. The model's arrays are resolved here, once, so
        applying a sim later is a plain copy.

        Args:
          event: The snapshot.
          model: The viewer's model, whose arrays the fields are mirrored into.
          data: The viewer's data, recomputed if the active sim's fields changed.
        """
    def spacing(self, model: mujoco.MjModel) -> float:
        """The grid spacing in use, resolving the automatic default."""
    def active_offset(self, model: mujoco.MjModel) -> np.ndarray | None:
        """Returns the active simulation's `(3,)` grid offset, or None."""
    def pick(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera,
        x: float,
        y: float,
        aspect_ratio: float,
        vis_options: mujoco.MjvOption,
    ) -> tuple[ux.PickResult, int]:
        """Picks the object under the cursor across the simulations drawn.

        Like `ux.Pick`, which it extends to the other simulations when they are
        drawn: each is picked at its grid offset, with its own model fields and
        pose, and the nearest hit wins. The point is in the hit sim's own
        coordinates, so after `set_active_sim` on that sim it can be used as is.

        Args:
          model: The viewer's model (written to while picking, restored after).
          data: The viewer's data, posed to the active sim.
          camera: The viewer's camera.
          x: Cursor position across the viewport, in [0, 1].
          y: Cursor position down the viewport, in [0, 1].
          aspect_ratio: The viewport's width over height.
          vis_options: The visualization options (geom groups to pick).

        Returns:
          The pick result and the global sim index it is in (the active one on a
          miss, or `-1` when `active_sim is None`).
        """
    def set_active_sim(
        self, sim: int, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Makes `sim` the active one and poses `data` from its last state.

        The sim side is told with the next `BatchSelectSnapshot` (see
        `select_snapshot`); `data` is seeded from the viewer's latest snapshot so
        the switch is visible before the sim side's next sync. Each simulation stays
        at its own grid cell, so the grid and free camera do not move.

        Args:
          sim: The global simulation index to activate, clamped to `0 .. nsim - 1`.
          model: The viewer's model.
          data: The viewer's data, posed to `sim`.
        """
    def select_snapshot(self) -> messages.BatchSelectSnapshot | None:
        """The viewer's request to the sim side, or None before a snapshot."""
    def view(self, model: mujoco.MjModel) -> BatchView | None:
        """This frame's input to `BatchedModelScene`, or None if not enabled."""
