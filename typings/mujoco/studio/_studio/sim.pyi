"""
MuJoCo platform simulation bindings for Link.
"""

import typing

__all__: list[str] = [
    "OthersVisibility",
    "PauseState",
    "SimHistory",
    "StepControl",
    "StepStatus",
]

class StepStatus:
    """
    Members:

      OK

      PAUSED

      AUTO_RESET

      DIVERGED
    """

    AUTO_RESET: typing.ClassVar[StepStatus]
    DIVERGED: typing.ClassVar[StepStatus]
    OK: typing.ClassVar[StepStatus]
    PAUSED: typing.ClassVar[StepStatus]
    __members__: typing.ClassVar[dict[str, StepStatus]]
    @typing.overload
    def __eq__(self, other: StepStatus) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: StepStatus) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class PauseState:
    """
    Members:

      UNPAUSED

      NORMAL_PAUSED
    """

    NORMAL_PAUSED: typing.ClassVar[PauseState]
    UNPAUSED: typing.ClassVar[PauseState]
    __members__: typing.ClassVar[dict[str, PauseState]]
    @typing.overload
    def __eq__(self, other: PauseState) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: PauseState) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class OthersVisibility:
    """
    Members:

      HIDDEN

      VISIBLE

      TRANSPARENT
    """

    HIDDEN: typing.ClassVar[OthersVisibility]
    TRANSPARENT: typing.ClassVar[OthersVisibility]
    VISIBLE: typing.ClassVar[OthersVisibility]
    __members__: typing.ClassVar[dict[str, OthersVisibility]]
    @typing.overload
    def __eq__(self, other: OthersVisibility) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: OthersVisibility) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class StepControl:
    def __init__(self) -> None: ...
    def advance(self, model: typing.Any, data: typing.Any) -> StepStatus:
        """
        Step physics forward, respecting speed settings and refresh budget.
        """
    def consume_single_step_request(self) -> bool:
        """
        Returns whether a single step is pending, clearing the request.
        """
    def force_sync(self) -> None:
        """
        Ensures the next Advance() will synchronize time and step once.
        """
    def get_noise_parameters(self) -> tuple[float, float]:
        """
        Returns the noise parameters.
        """
    def get_pause_state(self) -> PauseState:
        """
        Returns the current pause state.
        """
    def get_speed(self) -> float:
        """
        Returns the desired simulation speed as a percentage of real time.
        """
    def get_speed_measured(self) -> float:
        """
        Returns the measured simulation speed as a percentage of real time, or a negative value before the first measurement.
        """
    def request_single_step(self) -> None:
        """
        Request a single step if paused.
        """
    def set_noise_parameters(
        self,
        noise_scale: typing.SupportsFloat | typing.SupportsIndex,
        noise_rate: typing.SupportsFloat | typing.SupportsIndex,
    ) -> None:
        """
        Sets the noise parameters.
        """
    def set_pause_state(self, state: PauseState) -> None:
        """
        Sets the pause state of the simulation.
        """
    def set_speed(self, speed: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Sets the desired speed (clamped to [0.1%, 100%]).
        """

class SimHistory:
    def __init__(self) -> None: ...
    def capacity(self) -> int:
        """
        Returns the most states the buffer can hold, as set by init().
        """
    def get_index(self) -> int:
        """
        Returns the current history offset (0 is the most recent state).
        """
    def init(
        self,
        state_size: typing.SupportsInt | typing.SupportsIndex,
        max_history: typing.SupportsInt | typing.SupportsIndex = 2048,
        max_bytes: typing.SupportsInt | typing.SupportsIndex = 134217728,
    ) -> None:
        """
        Clears and initializes the history buffer to hold `state_size` mjtNum states.
        """
    def set_index(self, offset: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Sets the history offset (0 is the most recent state).
        """
    def set_size(self, size: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Sets the number of recorded states.
        """
    def size(self) -> int:
        """
        Returns the number of recorded states.
        """
