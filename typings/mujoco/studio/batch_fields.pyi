from collections.abc import Iterable

import mujoco

SUPPORTED_MODEL_FIELDS: frozenset[str]

def clear_sameframe_shortcuts(model: mujoco.MjModel, fields: Iterable[str]) -> None:
    """Makes `mj_kinematics` apply the local frames in `fields` in full.

    The compiler flags bodies' inertial frames, geoms and sites whose local frame
    is the identity (`*_sameframe`), and kinematics then copies the parent's pose
    instead of reading the frame; a per-simulation `geom_pos` written into such a
    model would be ignored. Clears the flags if `fields` names a local frame;
    nonzero to zero is the safe direction of change.

    Args:
      model: The model the fields are written into.
      fields: The names of the fields written.
    """

def update_geom_rbound(model: mujoco.MjModel, fields: Iterable[str]) -> None:
    """Refits `model.geom_rbound` when `fields` overrides geom size or asset ID.

    Keep in sync with `UpdateGeomRBound` in `studio/sim/batched_model.cc`.
    `mj_ray` culls geoms against `model.geom_rbound` (`ray_cull`), which is
    otherwise only recomputed by `mj_setConst`. Recomputes the bounding-sphere
    radius for primitives on `'geom_size'` and for heightfields and meshes on
    `'geom_dataid'`.

    Args:
      model: The model the fields were written into.
      fields: The names of the fields written.
    """
