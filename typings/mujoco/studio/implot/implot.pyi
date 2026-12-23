import collections.abc
import typing

import mujoco.studio.dear_imgui.dear_imgui

__all__: list[str] = [
    "Annotation",
    "Axis",
    "AxisFlags",
    "BarGroupsFlags",
    "BarsFlags",
    "BeginAlignedPlots",
    "BeginDragDropSourceAxis",
    "BeginDragDropSourceItem",
    "BeginDragDropSourcePlot",
    "BeginDragDropTargetAxis",
    "BeginDragDropTargetLegend",
    "BeginDragDropTargetPlot",
    "BeginLegendPopup",
    "BeginPlot",
    "BeginSubplots",
    "CancelPlotSelection",
    "Col",
    "ColormapScaleFlags",
    "Cond",
    "CreateContext",
    "DestroyContext",
    "DigitalFlags",
    "DragLineX",
    "DragLineY",
    "DragPoint",
    "DragRect",
    "DragToolFlags",
    "DummyFlags",
    "EndAlignedPlots",
    "EndDragDropSource",
    "EndDragDropTarget",
    "EndLegendPopup",
    "EndPlot",
    "EndSubplots",
    "ErrorBarsFlags",
    "Flags",
    "GetPlotLimits",
    "GetPlotMousePos",
    "GetPlotPos",
    "GetPlotSelection",
    "GetPlotSize",
    "HeatmapFlags",
    "HideNextItem",
    "HistogramFlags",
    "ImageFlags",
    "InfLinesFlags",
    "IsAxisHovered",
    "IsLegendEntryHovered",
    "IsPlotHovered",
    "IsPlotSelected",
    "IsSubplotsHovered",
    "ItemFlags",
    "LegendFlags",
    "LineFlags",
    "Location",
    "Marker",
    "MouseTextFlags",
    "PieChartFlags",
    "PixelsToPlot",
    "PlotBars",
    "PlotDigital",
    "PlotDummy",
    "PlotErrorBars",
    "PlotImage",
    "PlotLine",
    "PlotScatter",
    "PlotShaded",
    "PlotStairs",
    "PlotStems",
    "PlotText",
    "PlotToPixels",
    "Point",
    "PopPlotClipRect",
    "PopStyleColor",
    "PopStyleVar",
    "PushPlotClipRect",
    "PushStyleColor",
    "PushStyleVar",
    "Range",
    "Rect",
    "Scale",
    "ScatterFlags",
    "SetAxes",
    "SetAxis",
    "SetNextAxesLimits",
    "SetNextAxesToFit",
    "SetNextAxisLimits",
    "SetNextAxisToFit",
    "SetupAxes",
    "SetupAxesLimits",
    "SetupAxis",
    "SetupAxisFormat",
    "SetupAxisLimits",
    "SetupAxisLimitsConstraints",
    "SetupAxisScale",
    "SetupAxisTicks",
    "SetupAxisZoomConstraints",
    "SetupFinish",
    "SetupLegend",
    "SetupMouseText",
    "ShadedFlags",
    "StairsFlags",
    "StemsFlags",
    "StyleVar",
    "SubplotFlags",
    "TagX",
    "TagY",
    "TextFlags",
    "set_imgui_context",
    "set_implot_context",
]

class Point:
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        _x: typing.SupportsFloat | typing.SupportsIndex,
        _y: typing.SupportsFloat | typing.SupportsIndex,
    ) -> None: ...
    @typing.overload
    def __init__(
        self,
        arg0: tuple[
            typing.SupportsFloat | typing.SupportsIndex,
            typing.SupportsFloat | typing.SupportsIndex,
        ],
    ) -> None: ...
    @property
    def x(self) -> float: ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def y(self) -> float: ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class Range:
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        _min: typing.SupportsFloat | typing.SupportsIndex,
        _max: typing.SupportsFloat | typing.SupportsIndex,
    ) -> None: ...
    @typing.overload
    def __init__(
        self,
        arg0: tuple[
            typing.SupportsFloat | typing.SupportsIndex,
            typing.SupportsFloat | typing.SupportsIndex,
        ],
    ) -> None: ...
    @property
    def max(self) -> float: ...
    @max.setter
    def max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def min(self) -> float: ...
    @min.setter
    def min(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class Rect:
    x: Range
    y: Range
    @typing.overload
    def Clamp(self, p: Point) -> Point: ...
    @typing.overload
    def Clamp(
        self,
        x: typing.SupportsFloat | typing.SupportsIndex,
        y: typing.SupportsFloat | typing.SupportsIndex,
    ) -> Point: ...
    @typing.overload
    def Contains(self, p: Point) -> bool: ...
    @typing.overload
    def Contains(
        self,
        x: typing.SupportsFloat | typing.SupportsIndex,
        y: typing.SupportsFloat | typing.SupportsIndex,
    ) -> bool: ...
    def Max(self) -> Point: ...
    def Min(self) -> Point: ...
    def Size(self) -> Point: ...
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        x_min: typing.SupportsFloat | typing.SupportsIndex,
        x_max: typing.SupportsFloat | typing.SupportsIndex,
        y_min: typing.SupportsFloat | typing.SupportsIndex,
        y_max: typing.SupportsFloat | typing.SupportsIndex,
    ) -> None: ...
    @typing.overload
    def __init__(self, x: Range, y: Range) -> None: ...

class Axis:
    """
    Members:

      X1

      X2

      X3

      Y1

      Y2

      Y3
    """

    X1: typing.ClassVar[Axis]
    X2: typing.ClassVar[Axis]
    X3: typing.ClassVar[Axis]
    Y1: typing.ClassVar[Axis]
    Y2: typing.ClassVar[Axis]
    Y3: typing.ClassVar[Axis]
    __members__: typing.ClassVar[dict[str, Axis]]
    @typing.overload
    def __eq__(self, other: Axis) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Axis) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Flags:
    """
    Members:

      None_

      NoTitle

      NoLegend

      NoMouseText

      NoInputs

      NoMenus

      NoBoxSelect

      NoFrame

      Equal

      Crosshairs

      CanvasOnly
    """

    CanvasOnly: typing.ClassVar[Flags]
    Crosshairs: typing.ClassVar[Flags]
    Equal: typing.ClassVar[Flags]
    NoBoxSelect: typing.ClassVar[Flags]
    NoFrame: typing.ClassVar[Flags]
    NoInputs: typing.ClassVar[Flags]
    NoLegend: typing.ClassVar[Flags]
    NoMenus: typing.ClassVar[Flags]
    NoMouseText: typing.ClassVar[Flags]
    NoTitle: typing.ClassVar[Flags]
    None_: typing.ClassVar[Flags]
    __members__: typing.ClassVar[dict[str, Flags]]
    @typing.overload
    def __eq__(self, other: Flags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Flags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class AxisFlags:
    """
    Members:

      None_

      NoLabel

      NoGridLines

      NoTickMarks

      NoTickLabels

      NoInitialFit

      NoMenus

      NoSideSwitch

      NoHighlight

      Opposite

      Foreground

      Invert

      AutoFit

      RangeFit

      PanStretch

      LockMin

      LockMax

      Lock

      NoDecorations

      AuxDefault
    """

    AutoFit: typing.ClassVar[AxisFlags]
    AuxDefault: typing.ClassVar[AxisFlags]
    Foreground: typing.ClassVar[AxisFlags]
    Invert: typing.ClassVar[AxisFlags]
    Lock: typing.ClassVar[AxisFlags]
    LockMax: typing.ClassVar[AxisFlags]
    LockMin: typing.ClassVar[AxisFlags]
    NoDecorations: typing.ClassVar[AxisFlags]
    NoGridLines: typing.ClassVar[AxisFlags]
    NoHighlight: typing.ClassVar[AxisFlags]
    NoInitialFit: typing.ClassVar[AxisFlags]
    NoLabel: typing.ClassVar[AxisFlags]
    NoMenus: typing.ClassVar[AxisFlags]
    NoSideSwitch: typing.ClassVar[AxisFlags]
    NoTickLabels: typing.ClassVar[AxisFlags]
    NoTickMarks: typing.ClassVar[AxisFlags]
    None_: typing.ClassVar[AxisFlags]
    Opposite: typing.ClassVar[AxisFlags]
    PanStretch: typing.ClassVar[AxisFlags]
    RangeFit: typing.ClassVar[AxisFlags]
    __members__: typing.ClassVar[dict[str, AxisFlags]]
    @typing.overload
    def __eq__(self, other: AxisFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: AxisFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class SubplotFlags:
    """
    Members:

      None_

      NoTitle

      NoLegend

      NoMenus

      NoResize

      NoAlign

      ShareItems

      LinkRows

      LinkCols

      LinkAllX

      LinkAllY

      ColMajor
    """

    ColMajor: typing.ClassVar[SubplotFlags]
    LinkAllX: typing.ClassVar[SubplotFlags]
    LinkAllY: typing.ClassVar[SubplotFlags]
    LinkCols: typing.ClassVar[SubplotFlags]
    LinkRows: typing.ClassVar[SubplotFlags]
    NoAlign: typing.ClassVar[SubplotFlags]
    NoLegend: typing.ClassVar[SubplotFlags]
    NoMenus: typing.ClassVar[SubplotFlags]
    NoResize: typing.ClassVar[SubplotFlags]
    NoTitle: typing.ClassVar[SubplotFlags]
    None_: typing.ClassVar[SubplotFlags]
    ShareItems: typing.ClassVar[SubplotFlags]
    __members__: typing.ClassVar[dict[str, SubplotFlags]]
    @typing.overload
    def __eq__(self, other: SubplotFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: SubplotFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class LegendFlags:
    """
    Members:

      None_

      NoButtons

      NoHighlightItem

      NoHighlightAxis

      NoMenus

      Outside

      Horizontal

      Sort

      Reverse
    """

    Horizontal: typing.ClassVar[LegendFlags]
    NoButtons: typing.ClassVar[LegendFlags]
    NoHighlightAxis: typing.ClassVar[LegendFlags]
    NoHighlightItem: typing.ClassVar[LegendFlags]
    NoMenus: typing.ClassVar[LegendFlags]
    None_: typing.ClassVar[LegendFlags]
    Outside: typing.ClassVar[LegendFlags]
    Reverse: typing.ClassVar[LegendFlags]
    Sort: typing.ClassVar[LegendFlags]
    __members__: typing.ClassVar[dict[str, LegendFlags]]
    @typing.overload
    def __eq__(self, other: LegendFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: LegendFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class MouseTextFlags:
    """
    Members:

      None_

      NoAuxAxes

      NoFormat

      ShowAlways
    """

    NoAuxAxes: typing.ClassVar[MouseTextFlags]
    NoFormat: typing.ClassVar[MouseTextFlags]
    None_: typing.ClassVar[MouseTextFlags]
    ShowAlways: typing.ClassVar[MouseTextFlags]
    __members__: typing.ClassVar[dict[str, MouseTextFlags]]
    @typing.overload
    def __eq__(self, other: MouseTextFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: MouseTextFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class DragToolFlags:
    """
    Members:

      None_

      NoCursors

      NoFit

      NoInputs

      Delayed
    """

    Delayed: typing.ClassVar[DragToolFlags]
    NoCursors: typing.ClassVar[DragToolFlags]
    NoFit: typing.ClassVar[DragToolFlags]
    NoInputs: typing.ClassVar[DragToolFlags]
    None_: typing.ClassVar[DragToolFlags]
    __members__: typing.ClassVar[dict[str, DragToolFlags]]
    @typing.overload
    def __eq__(self, other: DragToolFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: DragToolFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ColormapScaleFlags:
    """
    Members:

      None_

      NoLabel

      Opposite

      Invert
    """

    Invert: typing.ClassVar[ColormapScaleFlags]
    NoLabel: typing.ClassVar[ColormapScaleFlags]
    None_: typing.ClassVar[ColormapScaleFlags]
    Opposite: typing.ClassVar[ColormapScaleFlags]
    __members__: typing.ClassVar[dict[str, ColormapScaleFlags]]
    @typing.overload
    def __eq__(self, other: ColormapScaleFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ColormapScaleFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ItemFlags:
    """
    Members:

      None_

      NoLegend

      NoFit
    """

    NoFit: typing.ClassVar[ItemFlags]
    NoLegend: typing.ClassVar[ItemFlags]
    None_: typing.ClassVar[ItemFlags]
    __members__: typing.ClassVar[dict[str, ItemFlags]]
    @typing.overload
    def __eq__(self, other: ItemFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ItemFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class LineFlags:
    """
    Members:

      None_

      Segments

      Loop

      SkipNaN

      NoClip

      Shaded
    """

    Loop: typing.ClassVar[LineFlags]
    NoClip: typing.ClassVar[LineFlags]
    None_: typing.ClassVar[LineFlags]
    Segments: typing.ClassVar[LineFlags]
    Shaded: typing.ClassVar[LineFlags]
    SkipNaN: typing.ClassVar[LineFlags]
    __members__: typing.ClassVar[dict[str, LineFlags]]
    @typing.overload
    def __eq__(self, other: LineFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: LineFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ScatterFlags:
    """
    Members:

      None_

      NoClip
    """

    NoClip: typing.ClassVar[ScatterFlags]
    None_: typing.ClassVar[ScatterFlags]
    __members__: typing.ClassVar[dict[str, ScatterFlags]]
    @typing.overload
    def __eq__(self, other: ScatterFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ScatterFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class StairsFlags:
    """
    Members:

      None_

      PreStep

      Shaded
    """

    None_: typing.ClassVar[StairsFlags]
    PreStep: typing.ClassVar[StairsFlags]
    Shaded: typing.ClassVar[StairsFlags]
    __members__: typing.ClassVar[dict[str, StairsFlags]]
    @typing.overload
    def __eq__(self, other: StairsFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: StairsFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ShadedFlags:
    """
    Members:

      None_
    """

    None_: typing.ClassVar[ShadedFlags]
    __members__: typing.ClassVar[dict[str, ShadedFlags]]
    @typing.overload
    def __eq__(self, other: ShadedFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ShadedFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class BarsFlags:
    """
    Members:

      None_

      Horizontal
    """

    Horizontal: typing.ClassVar[BarsFlags]
    None_: typing.ClassVar[BarsFlags]
    __members__: typing.ClassVar[dict[str, BarsFlags]]
    @typing.overload
    def __eq__(self, other: BarsFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: BarsFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class BarGroupsFlags:
    """
    Members:

      None_

      Horizontal

      Stacked
    """

    Horizontal: typing.ClassVar[BarGroupsFlags]
    None_: typing.ClassVar[BarGroupsFlags]
    Stacked: typing.ClassVar[BarGroupsFlags]
    __members__: typing.ClassVar[dict[str, BarGroupsFlags]]
    @typing.overload
    def __eq__(self, other: BarGroupsFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: BarGroupsFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ErrorBarsFlags:
    """
    Members:

      None_

      Horizontal
    """

    Horizontal: typing.ClassVar[ErrorBarsFlags]
    None_: typing.ClassVar[ErrorBarsFlags]
    __members__: typing.ClassVar[dict[str, ErrorBarsFlags]]
    @typing.overload
    def __eq__(self, other: ErrorBarsFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ErrorBarsFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class StemsFlags:
    """
    Members:

      None_

      Horizontal
    """

    Horizontal: typing.ClassVar[StemsFlags]
    None_: typing.ClassVar[StemsFlags]
    __members__: typing.ClassVar[dict[str, StemsFlags]]
    @typing.overload
    def __eq__(self, other: StemsFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: StemsFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class InfLinesFlags:
    """
    Members:

      None_

      Horizontal
    """

    Horizontal: typing.ClassVar[InfLinesFlags]
    None_: typing.ClassVar[InfLinesFlags]
    __members__: typing.ClassVar[dict[str, InfLinesFlags]]
    @typing.overload
    def __eq__(self, other: InfLinesFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: InfLinesFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class PieChartFlags:
    """
    Members:

      None_

      Normalize

      IgnoreHidden

      Exploding
    """

    Exploding: typing.ClassVar[PieChartFlags]
    IgnoreHidden: typing.ClassVar[PieChartFlags]
    None_: typing.ClassVar[PieChartFlags]
    Normalize: typing.ClassVar[PieChartFlags]
    __members__: typing.ClassVar[dict[str, PieChartFlags]]
    @typing.overload
    def __eq__(self, other: PieChartFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: PieChartFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class HeatmapFlags:
    """
    Members:

      None_

      ColMajor
    """

    ColMajor: typing.ClassVar[HeatmapFlags]
    None_: typing.ClassVar[HeatmapFlags]
    __members__: typing.ClassVar[dict[str, HeatmapFlags]]
    @typing.overload
    def __eq__(self, other: HeatmapFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: HeatmapFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class HistogramFlags:
    """
    Members:

      None_

      Horizontal

      Cumulative

      Density

      NoOutliers

      ColMajor
    """

    ColMajor: typing.ClassVar[HistogramFlags]
    Cumulative: typing.ClassVar[HistogramFlags]
    Density: typing.ClassVar[HistogramFlags]
    Horizontal: typing.ClassVar[HistogramFlags]
    NoOutliers: typing.ClassVar[HistogramFlags]
    None_: typing.ClassVar[HistogramFlags]
    __members__: typing.ClassVar[dict[str, HistogramFlags]]
    @typing.overload
    def __eq__(self, other: HistogramFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: HistogramFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class DigitalFlags:
    """
    Members:

      None_
    """

    None_: typing.ClassVar[DigitalFlags]
    __members__: typing.ClassVar[dict[str, DigitalFlags]]
    @typing.overload
    def __eq__(self, other: DigitalFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: DigitalFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ImageFlags:
    """
    Members:

      None_
    """

    None_: typing.ClassVar[ImageFlags]
    __members__: typing.ClassVar[dict[str, ImageFlags]]
    @typing.overload
    def __eq__(self, other: ImageFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: ImageFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class TextFlags:
    """
    Members:

      None_

      Vertical
    """

    None_: typing.ClassVar[TextFlags]
    Vertical: typing.ClassVar[TextFlags]
    __members__: typing.ClassVar[dict[str, TextFlags]]
    @typing.overload
    def __eq__(self, other: TextFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: TextFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class DummyFlags:
    """
    Members:

      None_
    """

    None_: typing.ClassVar[DummyFlags]
    __members__: typing.ClassVar[dict[str, DummyFlags]]
    @typing.overload
    def __eq__(self, other: DummyFlags) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: DummyFlags) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Cond:
    """
    Members:

      None_

      Always

      Once
    """

    Always: typing.ClassVar[Cond]
    None_: typing.ClassVar[Cond]
    Once: typing.ClassVar[Cond]
    __members__: typing.ClassVar[dict[str, Cond]]
    @typing.overload
    def __eq__(self, other: Cond) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Cond) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Col:
    """
    Members:

      FrameBg

      PlotBg

      PlotBorder

      LegendBg

      LegendBorder

      LegendText

      TitleText

      InlayText

      AxisText

      AxisGrid

      AxisTick

      AxisBg

      AxisBgHovered

      AxisBgActive

      Selection

      Crosshairs
    """

    AxisBg: typing.ClassVar[Col]
    AxisBgActive: typing.ClassVar[Col]
    AxisBgHovered: typing.ClassVar[Col]
    AxisGrid: typing.ClassVar[Col]
    AxisText: typing.ClassVar[Col]
    AxisTick: typing.ClassVar[Col]
    Crosshairs: typing.ClassVar[Col]
    FrameBg: typing.ClassVar[Col]
    InlayText: typing.ClassVar[Col]
    LegendBg: typing.ClassVar[Col]
    LegendBorder: typing.ClassVar[Col]
    LegendText: typing.ClassVar[Col]
    PlotBg: typing.ClassVar[Col]
    PlotBorder: typing.ClassVar[Col]
    Selection: typing.ClassVar[Col]
    TitleText: typing.ClassVar[Col]
    __members__: typing.ClassVar[dict[str, Col]]
    @typing.overload
    def __eq__(self, other: Col) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Col) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class StyleVar:
    """
    Members:

      DigitalSpacing

      PlotBorderSize

      MinorAlpha

      MajorTickLen

      MinorTickLen

      MajorTickSize

      MinorTickSize

      MajorGridSize

      MinorGridSize

      PlotPadding

      LabelPadding

      LegendPadding

      LegendInnerPadding

      LegendSpacing

      MousePosPadding

      AnnotationPadding

      FitPadding

      PlotDefaultSize

      PlotMinSize

      DigitalPadding
    """

    AnnotationPadding: typing.ClassVar[StyleVar]
    DigitalPadding: typing.ClassVar[StyleVar]
    DigitalSpacing: typing.ClassVar[StyleVar]
    FitPadding: typing.ClassVar[StyleVar]
    LabelPadding: typing.ClassVar[StyleVar]
    LegendInnerPadding: typing.ClassVar[StyleVar]
    LegendPadding: typing.ClassVar[StyleVar]
    LegendSpacing: typing.ClassVar[StyleVar]
    MajorGridSize: typing.ClassVar[StyleVar]
    MajorTickLen: typing.ClassVar[StyleVar]
    MajorTickSize: typing.ClassVar[StyleVar]
    MinorAlpha: typing.ClassVar[StyleVar]
    MinorGridSize: typing.ClassVar[StyleVar]
    MinorTickLen: typing.ClassVar[StyleVar]
    MinorTickSize: typing.ClassVar[StyleVar]
    MousePosPadding: typing.ClassVar[StyleVar]
    PlotBorderSize: typing.ClassVar[StyleVar]
    PlotDefaultSize: typing.ClassVar[StyleVar]
    PlotMinSize: typing.ClassVar[StyleVar]
    PlotPadding: typing.ClassVar[StyleVar]
    __members__: typing.ClassVar[dict[str, StyleVar]]
    @typing.overload
    def __eq__(self, other: StyleVar) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: StyleVar) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Scale:
    """
    Members:

      ImPlotScale_Linear

      ImPlotScale_Time

      ImPlotScale_Log10

      ImPlotScale_SymLog
    """

    ImPlotScale_Linear: typing.ClassVar[Scale]
    ImPlotScale_Log10: typing.ClassVar[Scale]
    ImPlotScale_SymLog: typing.ClassVar[Scale]
    ImPlotScale_Time: typing.ClassVar[Scale]
    __members__: typing.ClassVar[dict[str, Scale]]
    @typing.overload
    def __eq__(self, other: Scale) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Scale) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Marker:
    """
    Members:

      None_

      Circle

      Square

      Diamond

      Up

      Down

      Left

      Right

      Cross

      Plus

      Asterisk
    """

    Asterisk: typing.ClassVar[Marker]
    Circle: typing.ClassVar[Marker]
    Cross: typing.ClassVar[Marker]
    Diamond: typing.ClassVar[Marker]
    Down: typing.ClassVar[Marker]
    Left: typing.ClassVar[Marker]
    None_: typing.ClassVar[Marker]
    Plus: typing.ClassVar[Marker]
    Right: typing.ClassVar[Marker]
    Square: typing.ClassVar[Marker]
    Up: typing.ClassVar[Marker]
    __members__: typing.ClassVar[dict[str, Marker]]
    @typing.overload
    def __eq__(self, other: Marker) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Marker) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class Location:
    """
    Members:

      Center

      North

      South

      West

      East

      NorthWest

      NorthEast

      SouthWest

      SouthEast
    """

    Center: typing.ClassVar[Location]
    East: typing.ClassVar[Location]
    North: typing.ClassVar[Location]
    NorthEast: typing.ClassVar[Location]
    NorthWest: typing.ClassVar[Location]
    South: typing.ClassVar[Location]
    SouthEast: typing.ClassVar[Location]
    SouthWest: typing.ClassVar[Location]
    West: typing.ClassVar[Location]
    __members__: typing.ClassVar[dict[str, Location]]
    @typing.overload
    def __eq__(self, other: Location) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def __int__(self) -> int: ...
    @typing.overload
    def __ne__(self, other: Location) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool: ...
    def __setstate__(
        self, state: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

@typing.overload
def Annotation(
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    pix_offset: mujoco.studio.dear_imgui.dear_imgui.Vec2,
    clamp: bool,
    round: bool = False,
) -> None: ...
@typing.overload
def Annotation(
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    pix_offset: mujoco.studio.dear_imgui.dear_imgui.Vec2,
    clamp: bool,
    txt: str,
) -> None: ...
def BeginAlignedPlots(group_id: str, vertical: bool = True) -> bool: ...
def BeginDragDropSourceAxis(
    axis: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginDragDropSourceItem(
    label_id: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def BeginDragDropSourcePlot(
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginDragDropTargetAxis(
    axis: typing.SupportsInt | typing.SupportsIndex,
) -> bool: ...
def BeginDragDropTargetLegend() -> bool: ...
def BeginDragDropTargetPlot() -> bool: ...
def BeginLegendPopup(
    label_id: str, mouse_button: typing.SupportsInt | typing.SupportsIndex = 1
) -> bool: ...
def BeginPlot(
    title_id: str,
    size: mujoco.studio.dear_imgui.dear_imgui.Vec2 = ...,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginSubplots(
    title_id: str,
    rows: typing.SupportsInt | typing.SupportsIndex,
    cols: typing.SupportsInt | typing.SupportsIndex,
    size: mujoco.studio.dear_imgui.dear_imgui.Vec2,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    row_ratios: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]
    | None = None,
    col_ratios: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]
    | None = None,
) -> bool:
    """
    Begin a grid of subplots. When provided, row_ratios and col_ratios are applied as read-only per-frame overrides (splitter drags are not written back); pass them only on the initial frame for interactive resizing, or combine with SubplotFlags.NoResize.
    """

def CancelPlotSelection() -> None: ...
def CreateContext() -> int:
    """
    Creates a context and makes it current; returns its handle.
    """

def DestroyContext(ptr: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
    """
    Destroys the given context (0: the current one).
    """

def DragLineX(
    id: typing.SupportsInt | typing.SupportsIndex,
    x: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    thickness: typing.SupportsFloat | typing.SupportsIndex = 1,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float, bool, bool, bool]: ...
def DragLineY(
    id: typing.SupportsInt | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    thickness: typing.SupportsFloat | typing.SupportsIndex = 1,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float, bool, bool, bool]: ...
def DragPoint(
    id: typing.SupportsInt | typing.SupportsIndex,
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    size: typing.SupportsFloat | typing.SupportsIndex = 4,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float, float, bool, bool, bool]: ...
def DragRect(
    id: typing.SupportsInt | typing.SupportsIndex,
    x1: typing.SupportsFloat | typing.SupportsIndex,
    y1: typing.SupportsFloat | typing.SupportsIndex,
    x2: typing.SupportsFloat | typing.SupportsIndex,
    y2: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float, float, float, float, bool, bool, bool]: ...
def EndAlignedPlots() -> None: ...
def EndDragDropSource() -> None: ...
def EndDragDropTarget() -> None: ...
def EndLegendPopup() -> None: ...
def EndPlot() -> None: ...
def EndSubplots() -> None: ...
def GetPlotLimits(
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> Rect: ...
def GetPlotMousePos(
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> Point: ...
def GetPlotPos() -> mujoco.studio.dear_imgui.dear_imgui.Vec2: ...
def GetPlotSelection(
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> Rect: ...
def GetPlotSize() -> mujoco.studio.dear_imgui.dear_imgui.Vec2: ...
def HideNextItem(
    hidden: bool = True, cond: typing.SupportsInt | typing.SupportsIndex = ...
) -> None: ...
def IsAxisHovered(axis: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def IsLegendEntryHovered(label_id: str) -> bool: ...
def IsPlotHovered() -> bool: ...
def IsPlotSelected() -> bool: ...
def IsSubplotsHovered() -> bool: ...
@typing.overload
def PixelsToPlot(
    pix: mujoco.studio.dear_imgui.dear_imgui.Vec2,
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> Point: ...
@typing.overload
def PixelsToPlot(
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> Point: ...
def PlotBars(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    bar_size: typing.SupportsFloat | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotDigital(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotDummy(
    label_id: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def PlotErrorBars(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    err: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
@typing.overload
def PlotErrorBars(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    neg: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    pos: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotImage(
    label_id: str,
    tex_ref: typing.SupportsInt | typing.SupportsIndex,
    bounds_min: Point,
    bounds_max: Point,
    uv0: mujoco.studio.dear_imgui.dear_imgui.Vec2 = ...,
    uv1: mujoco.studio.dear_imgui.dear_imgui.Vec2 = ...,
    tint_col: mujoco.studio.dear_imgui.dear_imgui.Vec4 = ...,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def PlotLine(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotScatter(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
@typing.overload
def PlotShaded(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    yref: typing.SupportsFloat | typing.SupportsIndex = 0,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
@typing.overload
def PlotShaded(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotStairs(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotStems(
    label_id: str,
    xs: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ys: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    ref: typing.SupportsFloat | typing.SupportsIndex = 0,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
    stride: typing.SupportsInt | typing.SupportsIndex = 8,
) -> None: ...
def PlotText(
    text: str,
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    pix_offset: mujoco.studio.dear_imgui.dear_imgui.Vec2 = ...,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
@typing.overload
def PlotToPixels(
    plt: Point,
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> mujoco.studio.dear_imgui.dear_imgui.Vec2: ...
@typing.overload
def PlotToPixels(
    x: typing.SupportsFloat | typing.SupportsIndex,
    y: typing.SupportsFloat | typing.SupportsIndex,
    x_axis: typing.SupportsInt | typing.SupportsIndex = -1,
    y_axis: typing.SupportsInt | typing.SupportsIndex = -1,
) -> mujoco.studio.dear_imgui.dear_imgui.Vec2: ...
def PopPlotClipRect() -> None: ...
def PopStyleColor(count: typing.SupportsInt | typing.SupportsIndex = 1) -> None: ...
def PopStyleVar(count: typing.SupportsInt | typing.SupportsIndex = 1) -> None: ...
def PushPlotClipRect(
    expand: typing.SupportsFloat | typing.SupportsIndex = 0,
) -> None: ...
@typing.overload
def PushStyleColor(
    idx: typing.SupportsInt | typing.SupportsIndex,
    col: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
@typing.overload
def PushStyleColor(
    idx: typing.SupportsInt | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
) -> None: ...
@typing.overload
def PushStyleVar(
    idx: typing.SupportsInt | typing.SupportsIndex,
    val: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
@typing.overload
def PushStyleVar(
    idx: typing.SupportsInt | typing.SupportsIndex,
    val: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
@typing.overload
def PushStyleVar(
    idx: typing.SupportsInt | typing.SupportsIndex,
    val: mujoco.studio.dear_imgui.dear_imgui.Vec2,
) -> None: ...
def SetAxes(
    x_axis: typing.SupportsInt | typing.SupportsIndex,
    y_axis: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def SetAxis(axis: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def SetNextAxesLimits(
    x_min: typing.SupportsFloat | typing.SupportsIndex,
    x_max: typing.SupportsFloat | typing.SupportsIndex,
    y_min: typing.SupportsFloat | typing.SupportsIndex,
    y_max: typing.SupportsFloat | typing.SupportsIndex,
    cond: typing.SupportsInt | typing.SupportsIndex = ...,
) -> None: ...
def SetNextAxesToFit() -> None: ...
def SetNextAxisLimits(
    axis: typing.SupportsInt | typing.SupportsIndex,
    v_min: typing.SupportsFloat | typing.SupportsIndex,
    v_max: typing.SupportsFloat | typing.SupportsIndex,
    cond: typing.SupportsInt | typing.SupportsIndex = ...,
) -> None: ...
def SetNextAxisToFit(axis: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def SetupAxes(
    x_label: str,
    y_label: str,
    x_flags: typing.SupportsInt | typing.SupportsIndex = 0,
    y_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetupAxesLimits(
    x_min: typing.SupportsFloat | typing.SupportsIndex,
    x_max: typing.SupportsFloat | typing.SupportsIndex,
    y_min: typing.SupportsFloat | typing.SupportsIndex,
    y_max: typing.SupportsFloat | typing.SupportsIndex,
    cond: typing.SupportsInt | typing.SupportsIndex = ...,
) -> None: ...
def SetupAxis(
    axis: typing.SupportsInt | typing.SupportsIndex,
    label: str | None = None,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetupAxisFormat(
    axis: typing.SupportsInt | typing.SupportsIndex, fmt: str
) -> None: ...
def SetupAxisLimits(
    axis: typing.SupportsInt | typing.SupportsIndex,
    v_min: typing.SupportsFloat | typing.SupportsIndex,
    v_max: typing.SupportsFloat | typing.SupportsIndex,
    cond: typing.SupportsInt | typing.SupportsIndex = ...,
) -> None: ...
def SetupAxisLimitsConstraints(
    axis: typing.SupportsInt | typing.SupportsIndex,
    v_min: typing.SupportsFloat | typing.SupportsIndex,
    v_max: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetupAxisScale(
    axis: typing.SupportsInt | typing.SupportsIndex,
    scale: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def SetupAxisTicks(
    axis: typing.SupportsInt | typing.SupportsIndex,
    values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    labels: collections.abc.Sequence[str] = [],
    keep_default: bool = False,
) -> None: ...
def SetupAxisZoomConstraints(
    axis: typing.SupportsInt | typing.SupportsIndex,
    z_min: typing.SupportsFloat | typing.SupportsIndex,
    z_max: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetupFinish() -> None: ...
def SetupLegend(
    location: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetupMouseText(
    location: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
@typing.overload
def TagX(
    x: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    round: bool = False,
) -> None: ...
@typing.overload
def TagX(
    x: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    txt: str,
) -> None: ...
@typing.overload
def TagY(
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    round: bool = False,
) -> None: ...
@typing.overload
def TagY(
    y: typing.SupportsFloat | typing.SupportsIndex,
    col: mujoco.studio.dear_imgui.dear_imgui.Vec4,
    txt: str,
) -> None: ...
def set_imgui_context(ptr: typing.SupportsInt | typing.SupportsIndex) -> None:
    """
    Set ImGui context pointer.
    """

def set_implot_context(ptr: typing.SupportsInt | typing.SupportsIndex) -> None:
    """
    Set ImPlot context pointer.
    """
