"""
MuJoCo web viewer headless Studio UI, streamed to the browser
"""

import typing

__all__: list[str] = ["HeadlessUi"]

class HeadlessUi:
    def __init__(self, title: str, assets_dir: str = "") -> None: ...
    def close(self) -> None:
        """
        Destroys the ImGui and ImPlot contexts; later frames and uploads do nothing. Call it on the thread that draws the frames: ImGui's current context is process-wide, and the destructor runs wherever this object is garbage-collected.
        """
    def end_frame(self) -> None:
        """
        Ends the frame and queues it for the browser (see take_messages).
        """
    def end_session(self) -> None:
        """
        Stops streaming; new_frame() returns False until the next start_session().
        """
    def get_context(self) -> int: ...
    def get_implot_context(self) -> int: ...
    def last_frame_index(self) -> int:
        """
        Returns the index of the last frame take_messages() returned (0 before the first). The browser acks a frame by echoing its index.
        """
    def new_frame(self) -> bool:
        """
        Starts a headless ImGui frame, returning True once the frame is active. While a browser controls the UI, this returns at up to 60 frames per second (from its first input on). While no browser does, it returns False (no frame) after a short wait, so the caller's loop keeps running and can shut down.
        """
    def push_input(self, message: bytes) -> bool:
        """
        Queues an Input message from the browser for the next frame. Returns False, ignoring the message, if it is not one.
        """
    def start_session(self, handshake: bytes) -> bytes:
        """
        Starts streaming to a newly connected browser. Takes the browser's first /ui message (its Hello handshake) and returns the reply to send back. Raises ValueError for an incompatible browser. The first frame of a session re-sends everything.
        """
    def status_bar_window(self) -> tuple[float, float, float, float]:
        """
        Returns the browser's remote StatusBar window rect (x, y, width, height) in logical pixels, or all zeros when none is reported.
        """
    def take_messages(self) -> list:
        """
        Returns the messages to send to the browser now, one Studio UI wire command each: none until a new frame is ready, then the texture changes since the last frame returned followed by the newest frame, compressed against that last frame.
        """
    def upload_image(
        self,
        arg0: typing.SupportsInt | typing.SupportsIndex,
        arg1: bytes,
        arg2: typing.SupportsInt | typing.SupportsIndex,
        arg3: typing.SupportsInt | typing.SupportsIndex,
        arg4: typing.SupportsInt | typing.SupportsIndex,
    ) -> int: ...
