from typing import Protocol

import mujoco
import numpy as np
from _typeshed import Incomplete
from mujoco import batch as mujoco_batch
from mujoco.studio import batch_fields as batch_fields
from mujoco.studio import messages as messages

DEFAULT_NSIM: int

class BatchSource(Protocol):
    """Sim-side source of batched simulations attached to `ViewerHandle.batch`.

    Assign an implementation (such as `MjBatchSource(batch)` for a
    `mujoco.batch.Batch`) to `handle.batch` and `ViewerHandle.sync()` handles
    `BatchSelectSnapshot`, `StateEvent`, `PerturbSnapshot`, active-sim mirroring
    into `(model, data)`, `BatchModelFieldsSnapshot`, and attaching `BatchStates`
    to each `StateSnapshot`.

    Subclasses only need to implement `nsim`, `active_sim`, and `states`; the
    remaining hooks have no-op defaults for rollout-only or read-only backends.
    """
    @property
    def nsim(self) -> int:
        """Total number of simulations in the batch."""
    @property
    def active_sim(self) -> int | None:
        """Global simulation index mirrored into `(model, data)`, or `None`."""
    @property
    def default_shown_nsim(self) -> int:
        """Number of simulations streamed initially, before viewer selection."""
    def states(self, model: mujoco.MjModel, ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Returns `(rows, state_sig)` for simulation indices `ids`."""
    def matches(self, model: mujoco.MjModel) -> bool:
        """Returns whether the simulations have the layout of `model`.

        While this is false (e.g. after a model reload, until the plugin rebuilds
        its batch for the new model), the handle streams nothing and calls nothing
        else on the source.

        Args:
          model: The current simulation model.
        """
    def set_active_sim(
        self, sim: int | None, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Switches the active simulation and updates `(model, data)`."""
    def model_fields(
        self, model: mujoco.MjModel, ids: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Returns per-sim model fields sliced to `ids`."""
    def status(self, ids: np.ndarray) -> np.ndarray | None:
        """Returns `(len(ids),)` int32 `mjtWarning` codes, or `None`."""
    def sync_active(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Copies the active simulation into `(model, data)` after stepping."""
    def apply_state(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        state: np.ndarray,
        state_sig: int,
    ) -> None:
        """Writes a viewer edit or perturbation on `data` into `active_sim`."""
    def reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, key: int | None = None
    ) -> None:
        """Resets batched simulations (to `key` if given) and syncs `(model, data)`."""
    def apply_opt(self, model: mujoco.MjModel, opt: mujoco.MjOption) -> None:
        """Applies viewer-edited physics options to the batch."""
    def set_keyframe(
        self, model: mujoco.MjModel, data: mujoco.MjData, key: int
    ) -> None:
        """Copies saved keyframe `key` from `model` into the batch."""

class MjBatchSource(BatchSource):
    """Adapts a `mujoco.batch.Batch` to `ViewerHandle.batch`."""

    batch: Incomplete
    def __init__(
        self,
        batch: mujoco_batch.Batch,
        *,
        active_sim: int | None = 0,
        default_shown_nsim: int = ...,
    ) -> None:
        """Wraps `batch` as a `BatchSource`.

        Args:
          batch: The `mujoco.batch.Batch` to stream to the viewer.
          active_sim: Global simulation index mirrored into `(model, data)`, or
            `None` when `(model, data)` is a separate primary simulation and `batch`
            holds candidate rollouts around it (e.g. MPC).
          default_shown_nsim: Initial number of simulations to stream before the
            viewer selects a subset (clamped to `batch.nsim`).
        """
    @property
    def nsim(self) -> int: ...
    @property
    def active_sim(self) -> int | None: ...
    @property
    def default_shown_nsim(self) -> int: ...
    def matches(self, model: mujoco.MjModel) -> bool: ...
    def set_active_sim(
        self, sim: int | None, model: mujoco.MjModel, data: mujoco.MjData
    ) -> None:
        """Switches the active simulation and updates `(model, data)`."""
    def states(self, model: mujoco.MjModel, ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Returns `(rows, state_sig)` for simulation indices `ids`."""
    def model_fields(
        self, model: mujoco.MjModel, ids: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Returns per-sim model fields sliced to `ids`."""
    def status(self, ids: np.ndarray) -> np.ndarray | None: ...
    def sync_active(self, model: mujoco.MjModel, data: mujoco.MjData) -> None: ...
    def apply_state(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        state: np.ndarray,
        state_sig: int,
    ) -> None:
        """Writes a viewer edit or perturbation on `data` into `active_sim`."""
    def reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, key: int | None = None
    ) -> None:
        """Resets all simulations in the batch and mirrors the active one."""
    def apply_opt(self, model: mujoco.MjModel, opt: mujoco.MjOption) -> None:
        """Applies viewer-edited physics options to the active simulation."""
    def set_keyframe(
        self, model: mujoco.MjModel, data: mujoco.MjData, key: int
    ) -> None:
        """Copies saved keyframe `key` from `model` into the active simulation."""
