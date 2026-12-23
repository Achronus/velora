import collections.abc
import typing

__all__: list[str] = [
    "AlignTextToFramePadding",
    "ArrowButton",
    "BackendFlags",
    "Begin",
    "BeginChild",
    "BeginChildId",
    "BeginCombo",
    "BeginDisabled",
    "BeginGroup",
    "BeginItemTooltip",
    "BeginListBox",
    "BeginMainMenuBar",
    "BeginMenu",
    "BeginMenuBar",
    "BeginPopup",
    "BeginPopupContextItem",
    "BeginPopupContextVoid",
    "BeginPopupContextWindow",
    "BeginPopupModal",
    "BeginTabBar",
    "BeginTabItem",
    "BeginTable",
    "BeginTooltip",
    "Bullet",
    "BulletText",
    "Button",
    "ButtonFlags",
    "CalcItemWidth",
    "CalcTextSize",
    "Checkbox",
    "ChildFlags",
    "CloseCurrentPopup",
    "Col",
    "CollapsingHeader",
    "CollapsingHeader2",
    "ColorButton",
    "ColorConvertFloat4ToU32",
    "ColorConvertHSVtoRGB",
    "ColorConvertRGBtoHSV",
    "ColorConvertU32ToFloat4",
    "ColorEdit3",
    "ColorEdit4",
    "ColorEditFlags",
    "ColorPicker3",
    "ColorPicker4",
    "Columns",
    "Combo",
    "ComboFlags",
    "ComboStr",
    "Cond",
    "ConfigFlags",
    "CreateContext",
    "DataType",
    "DestroyContext",
    "Dir",
    "DockBuilderAddNode",
    "DockBuilderDockWindow",
    "DockBuilderFinish",
    "DockBuilderGetNode",
    "DockBuilderRemoveNode",
    "DockBuilderSetNodeSize",
    "DockBuilderSplitNode",
    "DockNodeFlags",
    "DockSpace",
    "DockSpaceOverMainViewport",
    "DragDropFlags",
    "DragFloat",
    "DragFloatN",
    "DragInt",
    "DragIntN",
    "DrawFlags",
    "DrawList",
    "Dummy",
    "End",
    "EndChild",
    "EndCombo",
    "EndDisabled",
    "EndFrame",
    "EndGroup",
    "EndListBox",
    "EndMainMenuBar",
    "EndMenu",
    "EndMenuBar",
    "EndPopup",
    "EndTabBar",
    "EndTabItem",
    "EndTable",
    "EndTooltip",
    "FocusedFlags",
    "Font",
    "FontAtlas",
    "GetBackgroundDrawList",
    "GetClipboardText",
    "GetColorU32",
    "GetColumnIndex",
    "GetColumnOffset",
    "GetColumnWidth",
    "GetColumnsCount",
    "GetContentRegionAvail",
    "GetContentRegionMax",
    "GetCurrentContext",
    "GetCursorPos",
    "GetCursorPosX",
    "GetCursorPosY",
    "GetCursorScreenPos",
    "GetCursorStartPos",
    "GetFontSize",
    "GetFontTexUvWhitePixel",
    "GetForegroundDrawList",
    "GetFrameCount",
    "GetFrameHeight",
    "GetFrameHeightWithSpacing",
    "GetID",
    "GetIO",
    "GetItemID",
    "GetItemRectMax",
    "GetItemRectMin",
    "GetItemRectSize",
    "GetKeyName",
    "GetKeyPressedAmount",
    "GetMouseClickedCount",
    "GetMouseCursor",
    "GetMouseDragDelta",
    "GetMousePos",
    "GetMousePosOnOpeningCurrentPopup",
    "GetScrollMaxX",
    "GetScrollMaxY",
    "GetScrollX",
    "GetScrollY",
    "GetStyle",
    "GetStyleColorVec4",
    "GetTextLineHeight",
    "GetTextLineHeightWithSpacing",
    "GetTime",
    "GetTreeNodeToLabelSpacing",
    "GetWindowContentRegionMax",
    "GetWindowContentRegionMin",
    "GetWindowDockID",
    "GetWindowDpiScale",
    "GetWindowDrawList",
    "GetWindowHeight",
    "GetWindowPos",
    "GetWindowSize",
    "GetWindowWidth",
    "HoveredFlags",
    "IO",
    "Image",
    "ImageButton",
    "Indent",
    "InputDouble",
    "InputFlags",
    "InputFloat",
    "InputFloatN",
    "InputInt",
    "InputIntN",
    "InputText",
    "InputTextFlags",
    "InputTextMultiline",
    "InputTextWithHint",
    "InvisibleButton",
    "IsAnyItemActive",
    "IsAnyItemFocused",
    "IsAnyItemHovered",
    "IsAnyMouseDown",
    "IsItemActivated",
    "IsItemActive",
    "IsItemClicked",
    "IsItemDeactivated",
    "IsItemDeactivatedAfterEdit",
    "IsItemEdited",
    "IsItemFocused",
    "IsItemHovered",
    "IsItemToggledOpen",
    "IsItemVisible",
    "IsKeyChordPressed",
    "IsKeyDown",
    "IsKeyPressed",
    "IsKeyReleased",
    "IsMouseClicked",
    "IsMouseDoubleClicked",
    "IsMouseDown",
    "IsMouseDragging",
    "IsMouseHoveringRect",
    "IsMousePosValid",
    "IsMouseReleased",
    "IsPopupOpen",
    "IsRectVisible",
    "IsWindowAppearing",
    "IsWindowCollapsed",
    "IsWindowDocked",
    "IsWindowFocused",
    "IsWindowHovered",
    "Key",
    "LabelText",
    "ListClipper",
    "MenuItem",
    "MenuItem2",
    "MouseButton",
    "MouseCursor",
    "MouseSource",
    "NewFrame",
    "NewLine",
    "NextColumn",
    "OpenPopup",
    "OpenPopupOnItemClick",
    "PopButtonRepeat",
    "PopClipRect",
    "PopFont",
    "PopID",
    "PopItemWidth",
    "PopStyleColor",
    "PopStyleVar",
    "PopTabStop",
    "PopTextWrapPos",
    "PopupFlags",
    "ProgressBar",
    "PushButtonRepeat",
    "PushClipRect",
    "PushFont",
    "PushID",
    "PushItemWidth",
    "PushStyleColor",
    "PushStyleVar",
    "PushTabStop",
    "PushTextWrapPos",
    "RadioButton",
    "Render",
    "ResetMouseDragDelta",
    "SameLine",
    "Selectable",
    "Selectable2",
    "SelectableFlags",
    "Separator",
    "SeparatorText",
    "SetClipboardText",
    "SetColorEditOptions",
    "SetColumnOffset",
    "SetColumnWidth",
    "SetCurrentContext",
    "SetCursorPos",
    "SetCursorPosX",
    "SetCursorPosY",
    "SetCursorScreenPos",
    "SetItemDefaultFocus",
    "SetItemTooltip",
    "SetKeyboardFocusHere",
    "SetMouseCursor",
    "SetNextFrameWantCaptureKeyboard",
    "SetNextFrameWantCaptureMouse",
    "SetNextItemAllowOverlap",
    "SetNextItemOpen",
    "SetNextItemShortcut",
    "SetNextItemWidth",
    "SetNextWindowBgAlpha",
    "SetNextWindowCollapsed",
    "SetNextWindowContentSize",
    "SetNextWindowDockID",
    "SetNextWindowFocus",
    "SetNextWindowPos",
    "SetNextWindowScroll",
    "SetNextWindowSize",
    "SetNextWindowSizeConstraints",
    "SetNextWindowViewport",
    "SetScrollFromPosX",
    "SetScrollFromPosY",
    "SetScrollHereX",
    "SetScrollHereY",
    "SetScrollX",
    "SetScrollY",
    "SetTabItemClosed",
    "SetTooltip",
    "SetWindowCollapsed",
    "SetWindowFocus",
    "SetWindowFontScale",
    "SetWindowPos",
    "SetWindowSize",
    "Shortcut",
    "ShowDemoWindow",
    "SliderAngle",
    "SliderFlags",
    "SliderFloat",
    "SliderFloatN",
    "SliderInt",
    "SliderIntN",
    "SmallButton",
    "SortDirection",
    "Spacing",
    "Style",
    "StyleColors",
    "StyleColorsClassic",
    "StyleColorsDark",
    "StyleColorsLight",
    "StyleVar",
    "TabBarFlags",
    "TabItemButton",
    "TabItemFlags",
    "TableAngledHeadersRow",
    "TableBgTarget",
    "TableColumnFlags",
    "TableFlags",
    "TableGetColumnCount",
    "TableGetColumnFlags",
    "TableGetColumnIndex",
    "TableGetColumnName",
    "TableGetHoveredColumn",
    "TableGetRowIndex",
    "TableHeader",
    "TableHeadersRow",
    "TableNextColumn",
    "TableNextRow",
    "TableRowFlags",
    "TableSetBgColor",
    "TableSetColumnEnabled",
    "TableSetColumnIndex",
    "TableSetupColumn",
    "TableSetupScrollFreeze",
    "Text",
    "TextColored",
    "TextDisabled",
    "TextLink",
    "TextLinkOpenURL",
    "TextUnformatted",
    "TextWrapped",
    "TreeNode",
    "TreeNodeEx",
    "TreeNodeFlags",
    "TreePop",
    "TreePush",
    "Unindent",
    "Value",
    "Vec2",
    "Vec4",
    "WindowFlags",
]

class Vec2:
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

class Vec4:
    @typing.overload
    def __init__(self) -> None: ...
    @typing.overload
    def __init__(
        self,
        _x: typing.SupportsFloat | typing.SupportsIndex,
        _y: typing.SupportsFloat | typing.SupportsIndex,
        _z: typing.SupportsFloat | typing.SupportsIndex,
        _w: typing.SupportsFloat | typing.SupportsIndex,
    ) -> None: ...
    @typing.overload
    def __init__(
        self,
        arg0: tuple[
            typing.SupportsFloat | typing.SupportsIndex,
            typing.SupportsFloat | typing.SupportsIndex,
            typing.SupportsFloat | typing.SupportsIndex,
            typing.SupportsFloat | typing.SupportsIndex,
        ],
    ) -> None: ...
    @property
    def w(self) -> float: ...
    @w.setter
    def w(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def x(self) -> float: ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def y(self) -> float: ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def z(self) -> float: ...
    @z.setter
    def z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class Style:
    ButtonTextAlign: Vec2
    CellPadding: Vec2
    FramePadding: Vec2
    ItemInnerSpacing: Vec2
    ItemSpacing: Vec2
    SelectableTextAlign: Vec2
    SeparatorTextAlign: Vec2
    SeparatorTextPadding: Vec2
    WindowMinSize: Vec2
    WindowPadding: Vec2
    WindowTitleAlign: Vec2
    @property
    def Alpha(self) -> float: ...
    @Alpha.setter
    def Alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def ChildBorderSize(self) -> float: ...
    @ChildBorderSize.setter
    def ChildBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ChildRounding(self) -> float: ...
    @ChildRounding.setter
    def ChildRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def Colors(self) -> StyleColors: ...
    @property
    def ColumnsMinSpacing(self) -> float: ...
    @ColumnsMinSpacing.setter
    def ColumnsMinSpacing(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def DisabledAlpha(self) -> float: ...
    @DisabledAlpha.setter
    def DisabledAlpha(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def DockingSeparatorSize(self) -> float: ...
    @DockingSeparatorSize.setter
    def DockingSeparatorSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def FontScaleDpi(self) -> float: ...
    @FontScaleDpi.setter
    def FontScaleDpi(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def FontScaleMain(self) -> float: ...
    @FontScaleMain.setter
    def FontScaleMain(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def FontSizeBase(self) -> float: ...
    @FontSizeBase.setter
    def FontSizeBase(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def FrameBorderSize(self) -> float: ...
    @FrameBorderSize.setter
    def FrameBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def FrameRounding(self) -> float: ...
    @FrameRounding.setter
    def FrameRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def GrabMinSize(self) -> float: ...
    @GrabMinSize.setter
    def GrabMinSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def GrabRounding(self) -> float: ...
    @GrabRounding.setter
    def GrabRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ImageBorderSize(self) -> float: ...
    @ImageBorderSize.setter
    def ImageBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ImageRounding(self) -> float: ...
    @ImageRounding.setter
    def ImageRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def IndentSpacing(self) -> float: ...
    @IndentSpacing.setter
    def IndentSpacing(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def PopupBorderSize(self) -> float: ...
    @PopupBorderSize.setter
    def PopupBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def PopupRounding(self) -> float: ...
    @PopupRounding.setter
    def PopupRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ScrollbarPadding(self) -> float: ...
    @ScrollbarPadding.setter
    def ScrollbarPadding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ScrollbarRounding(self) -> float: ...
    @ScrollbarRounding.setter
    def ScrollbarRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def ScrollbarSize(self) -> float: ...
    @ScrollbarSize.setter
    def ScrollbarSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def SeparatorSize(self) -> float: ...
    @SeparatorSize.setter
    def SeparatorSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def SeparatorTextBorderSize(self) -> float: ...
    @SeparatorTextBorderSize.setter
    def SeparatorTextBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def TabBarBorderSize(self) -> float: ...
    @TabBarBorderSize.setter
    def TabBarBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def TabBarOverlineSize(self) -> float: ...
    @TabBarOverlineSize.setter
    def TabBarOverlineSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def TabBorderSize(self) -> float: ...
    @TabBorderSize.setter
    def TabBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def TabRounding(self) -> float: ...
    @TabRounding.setter
    def TabRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def WindowBorderSize(self) -> float: ...
    @WindowBorderSize.setter
    def WindowBorderSize(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def WindowRounding(self) -> float: ...
    @WindowRounding.setter
    def WindowRounding(
        self, arg0: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...

class Font: ...

class FontAtlas:
    def __getitem__(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> Font: ...
    def __len__(self) -> int: ...

class IO:
    ConfigErrorRecoveryEnableAssert: bool
    ConfigErrorRecoveryEnableDebugLog: bool
    ConfigErrorRecoveryEnableTooltip: bool
    DisplaySize: Vec2
    WantSaveIniSettings: bool
    @property
    def BackendFlags(self) -> int: ...
    @BackendFlags.setter
    def BackendFlags(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def ConfigFlags(self) -> int: ...
    @ConfigFlags.setter
    def ConfigFlags(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def DeltaTime(self) -> float: ...
    @property
    def FontGlobalScale(self) -> float: ...
    @property
    def Fonts(self) -> FontAtlas: ...
    @property
    def Framerate(self) -> float: ...
    @property
    def KeyAlt(self) -> bool: ...
    @property
    def KeyCtrl(self) -> bool: ...
    @property
    def KeyShift(self) -> bool: ...
    @property
    def KeySuper(self) -> bool: ...
    @property
    def MouseDelta(self) -> Vec2: ...
    @property
    def MousePos(self) -> Vec2: ...
    @property
    def MouseWheel(self) -> float: ...
    @property
    def WantCaptureKeyboard(self) -> bool: ...
    @property
    def WantCaptureMouse(self) -> bool: ...

class ListClipper:
    def Begin(
        self,
        items_count: typing.SupportsInt | typing.SupportsIndex,
        items_height: typing.SupportsFloat | typing.SupportsIndex = -1.0,
    ) -> None: ...
    def End(self) -> None: ...
    def IncludeItemByIndex(
        self, item_index: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    def IncludeItemsByIndex(
        self,
        item_begin: typing.SupportsInt | typing.SupportsIndex,
        item_end: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...
    def SeekCursorForItem(
        self, item_index: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    def Step(self) -> bool: ...
    def __init__(self) -> None: ...
    @property
    def DisplayEnd(self) -> int: ...
    @property
    def DisplayStart(self) -> int: ...

class DrawList:
    def AddCircle(
        self,
        center: Vec2,
        radius: typing.SupportsFloat | typing.SupportsIndex,
        col: typing.SupportsInt | typing.SupportsIndex,
        num_segments: typing.SupportsInt | typing.SupportsIndex = 0,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    ) -> None: ...
    def AddCircleFilled(
        self,
        center: Vec2,
        radius: typing.SupportsFloat | typing.SupportsIndex,
        col: typing.SupportsInt | typing.SupportsIndex,
        num_segments: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    def AddConvexPolyFilled(
        self,
        points: collections.abc.Sequence[Vec2],
        col: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...
    def AddLine(
        self,
        p1: Vec2,
        p2: Vec2,
        col: typing.SupportsInt | typing.SupportsIndex,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    ) -> None: ...
    def AddPolyline(
        self,
        points: collections.abc.Sequence[Vec2],
        col: typing.SupportsInt | typing.SupportsIndex,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
        flags: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    def AddRect(
        self,
        p_min: Vec2,
        p_max: Vec2,
        col: typing.SupportsInt | typing.SupportsIndex,
        rounding: typing.SupportsFloat | typing.SupportsIndex = 0.0,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
        flags: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    def AddRectFilled(
        self,
        p_min: Vec2,
        p_max: Vec2,
        col: typing.SupportsInt | typing.SupportsIndex,
        rounding: typing.SupportsFloat | typing.SupportsIndex = 0.0,
        flags: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    def AddText(
        self, pos: Vec2, col: typing.SupportsInt | typing.SupportsIndex, text: str
    ) -> None: ...
    def AddTriangle(
        self,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        col: typing.SupportsInt | typing.SupportsIndex,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    ) -> None: ...
    def AddTriangleFilled(
        self,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        col: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...
    def PathArcTo(
        self,
        center: Vec2,
        radius: typing.SupportsFloat | typing.SupportsIndex,
        a_min: typing.SupportsFloat | typing.SupportsIndex,
        a_max: typing.SupportsFloat | typing.SupportsIndex,
        num_segments: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...
    def PathClear(self) -> None: ...
    def PathFillConvex(
        self, col: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    def PathLineTo(self, pos: Vec2) -> None: ...
    def PathStroke(
        self,
        col: typing.SupportsInt | typing.SupportsIndex,
        thickness: typing.SupportsFloat | typing.SupportsIndex = 1.0,
        flags: typing.SupportsInt | typing.SupportsIndex = 0,
    ) -> None: ...

class WindowFlags:
    """
    Members:

      None_

      NoTitleBar

      NoResize

      NoMove

      NoScrollbar

      NoScrollWithMouse

      NoCollapse

      AlwaysAutoResize

      NoBackground

      NoSavedSettings

      NoMouseInputs

      MenuBar

      HorizontalScrollbar

      NoFocusOnAppearing

      NoBringToFrontOnFocus

      AlwaysVerticalScrollbar

      AlwaysHorizontalScrollbar

      NoNavInputs

      NoNavFocus

      UnsavedDocument

      NoDocking

      NoNav

      NoDecoration

      NoInputs

      ChildWindow

      Tooltip

      Popup

      Modal

      ChildMenu

      DockNodeHost
    """

    AlwaysAutoResize: typing.ClassVar[WindowFlags]
    AlwaysHorizontalScrollbar: typing.ClassVar[WindowFlags]
    AlwaysVerticalScrollbar: typing.ClassVar[WindowFlags]
    ChildMenu: typing.ClassVar[WindowFlags]
    ChildWindow: typing.ClassVar[WindowFlags]
    DockNodeHost: typing.ClassVar[WindowFlags]
    HorizontalScrollbar: typing.ClassVar[WindowFlags]
    MenuBar: typing.ClassVar[WindowFlags]
    Modal: typing.ClassVar[WindowFlags]
    NoBackground: typing.ClassVar[WindowFlags]
    NoBringToFrontOnFocus: typing.ClassVar[WindowFlags]
    NoCollapse: typing.ClassVar[WindowFlags]
    NoDecoration: typing.ClassVar[WindowFlags]
    NoDocking: typing.ClassVar[WindowFlags]
    NoFocusOnAppearing: typing.ClassVar[WindowFlags]
    NoInputs: typing.ClassVar[WindowFlags]
    NoMouseInputs: typing.ClassVar[WindowFlags]
    NoMove: typing.ClassVar[WindowFlags]
    NoNav: typing.ClassVar[WindowFlags]
    NoNavFocus: typing.ClassVar[WindowFlags]
    NoNavInputs: typing.ClassVar[WindowFlags]
    NoResize: typing.ClassVar[WindowFlags]
    NoSavedSettings: typing.ClassVar[WindowFlags]
    NoScrollWithMouse: typing.ClassVar[WindowFlags]
    NoScrollbar: typing.ClassVar[WindowFlags]
    NoTitleBar: typing.ClassVar[WindowFlags]
    None_: typing.ClassVar[WindowFlags]
    Popup: typing.ClassVar[WindowFlags]
    Tooltip: typing.ClassVar[WindowFlags]
    UnsavedDocument: typing.ClassVar[WindowFlags]
    __members__: typing.ClassVar[dict[str, WindowFlags]]
    @typing.overload
    def __eq__(self, other: WindowFlags) -> bool: ...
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
    def __ne__(self, other: WindowFlags) -> bool: ...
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

class ChildFlags:
    """
    Members:

      None_

      Borders

      AlwaysUseWindowPadding

      ResizeX

      ResizeY

      AutoResizeX

      AutoResizeY

      AlwaysAutoResize

      FrameStyle

      NavFlattened
    """

    AlwaysAutoResize: typing.ClassVar[ChildFlags]
    AlwaysUseWindowPadding: typing.ClassVar[ChildFlags]
    AutoResizeX: typing.ClassVar[ChildFlags]
    AutoResizeY: typing.ClassVar[ChildFlags]
    Borders: typing.ClassVar[ChildFlags]
    FrameStyle: typing.ClassVar[ChildFlags]
    NavFlattened: typing.ClassVar[ChildFlags]
    None_: typing.ClassVar[ChildFlags]
    ResizeX: typing.ClassVar[ChildFlags]
    ResizeY: typing.ClassVar[ChildFlags]
    __members__: typing.ClassVar[dict[str, ChildFlags]]
    @typing.overload
    def __eq__(self, other: ChildFlags) -> bool: ...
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
    def __ne__(self, other: ChildFlags) -> bool: ...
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

class InputTextFlags:
    """
    Members:

      None_

      CharsDecimal

      CharsHexadecimal

      CharsScientific

      CharsUppercase

      CharsNoBlank

      AllowTabInput

      EnterReturnsTrue

      EscapeClearsAll

      CtrlEnterForNewLine

      ReadOnly

      Password

      AlwaysOverwrite

      AutoSelectAll

      ParseEmptyRefVal

      DisplayEmptyRefVal

      NoHorizontalScroll

      NoUndoRedo

      CallbackCompletion

      CallbackHistory

      CallbackAlways

      CallbackCharFilter

      CallbackResize

      CallbackEdit

      WordWrap
    """

    AllowTabInput: typing.ClassVar[InputTextFlags]
    AlwaysOverwrite: typing.ClassVar[InputTextFlags]
    AutoSelectAll: typing.ClassVar[InputTextFlags]
    CallbackAlways: typing.ClassVar[InputTextFlags]
    CallbackCharFilter: typing.ClassVar[InputTextFlags]
    CallbackCompletion: typing.ClassVar[InputTextFlags]
    CallbackEdit: typing.ClassVar[InputTextFlags]
    CallbackHistory: typing.ClassVar[InputTextFlags]
    CallbackResize: typing.ClassVar[InputTextFlags]
    CharsDecimal: typing.ClassVar[InputTextFlags]
    CharsHexadecimal: typing.ClassVar[InputTextFlags]
    CharsNoBlank: typing.ClassVar[InputTextFlags]
    CharsScientific: typing.ClassVar[InputTextFlags]
    CharsUppercase: typing.ClassVar[InputTextFlags]
    CtrlEnterForNewLine: typing.ClassVar[InputTextFlags]
    DisplayEmptyRefVal: typing.ClassVar[InputTextFlags]
    EnterReturnsTrue: typing.ClassVar[InputTextFlags]
    EscapeClearsAll: typing.ClassVar[InputTextFlags]
    NoHorizontalScroll: typing.ClassVar[InputTextFlags]
    NoUndoRedo: typing.ClassVar[InputTextFlags]
    None_: typing.ClassVar[InputTextFlags]
    ParseEmptyRefVal: typing.ClassVar[InputTextFlags]
    Password: typing.ClassVar[InputTextFlags]
    ReadOnly: typing.ClassVar[InputTextFlags]
    WordWrap: typing.ClassVar[InputTextFlags]
    __members__: typing.ClassVar[dict[str, InputTextFlags]]
    @typing.overload
    def __eq__(self, other: InputTextFlags) -> bool: ...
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
    def __ne__(self, other: InputTextFlags) -> bool: ...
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

class TreeNodeFlags:
    """
    Members:

      None_

      Selected

      Framed

      AllowOverlap

      NoTreePushOnOpen

      NoAutoOpenOnLog

      DefaultOpen

      OpenOnDoubleClick

      OpenOnArrow

      Leaf

      Bullet

      FramePadding

      SpanAvailWidth

      SpanFullWidth

      SpanLabelWidth

      SpanAllColumns

      NavLeftJumpsBackHere

      CollapsingHeader
    """

    AllowOverlap: typing.ClassVar[TreeNodeFlags]
    Bullet: typing.ClassVar[TreeNodeFlags]
    CollapsingHeader: typing.ClassVar[TreeNodeFlags]
    DefaultOpen: typing.ClassVar[TreeNodeFlags]
    FramePadding: typing.ClassVar[TreeNodeFlags]
    Framed: typing.ClassVar[TreeNodeFlags]
    Leaf: typing.ClassVar[TreeNodeFlags]
    NavLeftJumpsBackHere: typing.ClassVar[TreeNodeFlags]
    NoAutoOpenOnLog: typing.ClassVar[TreeNodeFlags]
    NoTreePushOnOpen: typing.ClassVar[TreeNodeFlags]
    None_: typing.ClassVar[TreeNodeFlags]
    OpenOnArrow: typing.ClassVar[TreeNodeFlags]
    OpenOnDoubleClick: typing.ClassVar[TreeNodeFlags]
    Selected: typing.ClassVar[TreeNodeFlags]
    SpanAllColumns: typing.ClassVar[TreeNodeFlags]
    SpanAvailWidth: typing.ClassVar[TreeNodeFlags]
    SpanFullWidth: typing.ClassVar[TreeNodeFlags]
    SpanLabelWidth: typing.ClassVar[TreeNodeFlags]
    __members__: typing.ClassVar[dict[str, TreeNodeFlags]]
    @typing.overload
    def __eq__(self, other: TreeNodeFlags) -> bool: ...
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
    def __ne__(self, other: TreeNodeFlags) -> bool: ...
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

class PopupFlags:
    """
    Members:

      None_

      MouseButtonLeft

      MouseButtonRight

      MouseButtonMiddle

      MouseButtonMask

      NoReopen

      NoOpenOverExistingPopup

      NoOpenOverItems

      AnyPopupId

      AnyPopupLevel

      AnyPopup
    """

    AnyPopup: typing.ClassVar[PopupFlags]
    AnyPopupId: typing.ClassVar[PopupFlags]
    AnyPopupLevel: typing.ClassVar[PopupFlags]
    MouseButtonLeft: typing.ClassVar[PopupFlags]
    MouseButtonMask: typing.ClassVar[PopupFlags]
    MouseButtonMiddle: typing.ClassVar[PopupFlags]
    MouseButtonRight: typing.ClassVar[PopupFlags]
    NoOpenOverExistingPopup: typing.ClassVar[PopupFlags]
    NoOpenOverItems: typing.ClassVar[PopupFlags]
    NoReopen: typing.ClassVar[PopupFlags]
    None_: typing.ClassVar[PopupFlags]
    __members__: typing.ClassVar[dict[str, PopupFlags]]
    @typing.overload
    def __eq__(self, other: PopupFlags) -> bool: ...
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
    def __ne__(self, other: PopupFlags) -> bool: ...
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

class SelectableFlags:
    """
    Members:

      None_

      DontClosePopups

      SpanAllColumns

      AllowDoubleClick

      Disabled

      AllowOverlap
    """

    AllowDoubleClick: typing.ClassVar[SelectableFlags]
    AllowOverlap: typing.ClassVar[SelectableFlags]
    Disabled: typing.ClassVar[SelectableFlags]
    DontClosePopups: typing.ClassVar[SelectableFlags]
    None_: typing.ClassVar[SelectableFlags]
    SpanAllColumns: typing.ClassVar[SelectableFlags]
    __members__: typing.ClassVar[dict[str, SelectableFlags]]
    @typing.overload
    def __eq__(self, other: SelectableFlags) -> bool: ...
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
    def __ne__(self, other: SelectableFlags) -> bool: ...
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

class ComboFlags:
    """
    Members:

      None_

      PopupAlignLeft

      HeightSmall

      HeightRegular

      HeightLarge

      HeightLargest

      NoArrowButton

      NoPreview

      WidthFitPreview

      HeightMask
    """

    HeightLarge: typing.ClassVar[ComboFlags]
    HeightLargest: typing.ClassVar[ComboFlags]
    HeightMask: typing.ClassVar[ComboFlags]
    HeightRegular: typing.ClassVar[ComboFlags]
    HeightSmall: typing.ClassVar[ComboFlags]
    NoArrowButton: typing.ClassVar[ComboFlags]
    NoPreview: typing.ClassVar[ComboFlags]
    None_: typing.ClassVar[ComboFlags]
    PopupAlignLeft: typing.ClassVar[ComboFlags]
    WidthFitPreview: typing.ClassVar[ComboFlags]
    __members__: typing.ClassVar[dict[str, ComboFlags]]
    @typing.overload
    def __eq__(self, other: ComboFlags) -> bool: ...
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
    def __ne__(self, other: ComboFlags) -> bool: ...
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

class TabBarFlags:
    """
    Members:

      None_

      Reorderable

      AutoSelectNewTabs

      TabListPopupButton

      NoCloseWithMiddleMouseButton

      NoTabListScrollingButtons

      NoTooltip

      DrawSelectedOverline

      FittingPolicyResizeDown

      FittingPolicyScroll

      FittingPolicyMask

      FittingPolicyDefault
    """

    AutoSelectNewTabs: typing.ClassVar[TabBarFlags]
    DrawSelectedOverline: typing.ClassVar[TabBarFlags]
    FittingPolicyDefault: typing.ClassVar[TabBarFlags]
    FittingPolicyMask: typing.ClassVar[TabBarFlags]
    FittingPolicyResizeDown: typing.ClassVar[TabBarFlags]
    FittingPolicyScroll: typing.ClassVar[TabBarFlags]
    NoCloseWithMiddleMouseButton: typing.ClassVar[TabBarFlags]
    NoTabListScrollingButtons: typing.ClassVar[TabBarFlags]
    NoTooltip: typing.ClassVar[TabBarFlags]
    None_: typing.ClassVar[TabBarFlags]
    Reorderable: typing.ClassVar[TabBarFlags]
    TabListPopupButton: typing.ClassVar[TabBarFlags]
    __members__: typing.ClassVar[dict[str, TabBarFlags]]
    @typing.overload
    def __eq__(self, other: TabBarFlags) -> bool: ...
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
    def __ne__(self, other: TabBarFlags) -> bool: ...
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

class TabItemFlags:
    """
    Members:

      None_

      UnsavedDocument

      SetSelected

      NoCloseWithMiddleMouseButton

      NoPushId

      NoTooltip

      NoReorder

      Leading

      Trailing

      NoAssumedClosure
    """

    Leading: typing.ClassVar[TabItemFlags]
    NoAssumedClosure: typing.ClassVar[TabItemFlags]
    NoCloseWithMiddleMouseButton: typing.ClassVar[TabItemFlags]
    NoPushId: typing.ClassVar[TabItemFlags]
    NoReorder: typing.ClassVar[TabItemFlags]
    NoTooltip: typing.ClassVar[TabItemFlags]
    None_: typing.ClassVar[TabItemFlags]
    SetSelected: typing.ClassVar[TabItemFlags]
    Trailing: typing.ClassVar[TabItemFlags]
    UnsavedDocument: typing.ClassVar[TabItemFlags]
    __members__: typing.ClassVar[dict[str, TabItemFlags]]
    @typing.overload
    def __eq__(self, other: TabItemFlags) -> bool: ...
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
    def __ne__(self, other: TabItemFlags) -> bool: ...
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

class FocusedFlags:
    """
    Members:

      None_

      ChildWindows

      RootWindow

      AnyWindow

      NoPopupHierarchy

      DockHierarchy

      RootAndChildWindows
    """

    AnyWindow: typing.ClassVar[FocusedFlags]
    ChildWindows: typing.ClassVar[FocusedFlags]
    DockHierarchy: typing.ClassVar[FocusedFlags]
    NoPopupHierarchy: typing.ClassVar[FocusedFlags]
    None_: typing.ClassVar[FocusedFlags]
    RootAndChildWindows: typing.ClassVar[FocusedFlags]
    RootWindow: typing.ClassVar[FocusedFlags]
    __members__: typing.ClassVar[dict[str, FocusedFlags]]
    @typing.overload
    def __eq__(self, other: FocusedFlags) -> bool: ...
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
    def __ne__(self, other: FocusedFlags) -> bool: ...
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

class HoveredFlags:
    """
    Members:

      None_

      ChildWindows

      RootWindow

      AnyWindow

      NoPopupHierarchy

      DockHierarchy

      AllowWhenBlockedByPopup

      AllowWhenBlockedByActiveItem

      AllowWhenOverlappedByItem

      AllowWhenOverlappedByWindow

      AllowWhenDisabled

      NoNavOverride

      AllowWhenOverlapped

      RectOnly

      RootAndChildWindows

      ForTooltip

      Stationary

      DelayNone

      DelayShort

      DelayNormal

      NoSharedDelay
    """

    AllowWhenBlockedByActiveItem: typing.ClassVar[HoveredFlags]
    AllowWhenBlockedByPopup: typing.ClassVar[HoveredFlags]
    AllowWhenDisabled: typing.ClassVar[HoveredFlags]
    AllowWhenOverlapped: typing.ClassVar[HoveredFlags]
    AllowWhenOverlappedByItem: typing.ClassVar[HoveredFlags]
    AllowWhenOverlappedByWindow: typing.ClassVar[HoveredFlags]
    AnyWindow: typing.ClassVar[HoveredFlags]
    ChildWindows: typing.ClassVar[HoveredFlags]
    DelayNone: typing.ClassVar[HoveredFlags]
    DelayNormal: typing.ClassVar[HoveredFlags]
    DelayShort: typing.ClassVar[HoveredFlags]
    DockHierarchy: typing.ClassVar[HoveredFlags]
    ForTooltip: typing.ClassVar[HoveredFlags]
    NoNavOverride: typing.ClassVar[HoveredFlags]
    NoPopupHierarchy: typing.ClassVar[HoveredFlags]
    NoSharedDelay: typing.ClassVar[HoveredFlags]
    None_: typing.ClassVar[HoveredFlags]
    RectOnly: typing.ClassVar[HoveredFlags]
    RootAndChildWindows: typing.ClassVar[HoveredFlags]
    RootWindow: typing.ClassVar[HoveredFlags]
    Stationary: typing.ClassVar[HoveredFlags]
    __members__: typing.ClassVar[dict[str, HoveredFlags]]
    @typing.overload
    def __eq__(self, other: HoveredFlags) -> bool: ...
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
    def __ne__(self, other: HoveredFlags) -> bool: ...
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

class DockNodeFlags:
    """
    Members:

      None_

      KeepAliveOnly

      NoDockingOverCentralNode

      PassthruCentralNode

      NoDockingSplit

      NoResize

      AutoHideTabBar

      NoUndocking
    """

    AutoHideTabBar: typing.ClassVar[DockNodeFlags]
    KeepAliveOnly: typing.ClassVar[DockNodeFlags]
    NoDockingOverCentralNode: typing.ClassVar[DockNodeFlags]
    NoDockingSplit: typing.ClassVar[DockNodeFlags]
    NoResize: typing.ClassVar[DockNodeFlags]
    NoUndocking: typing.ClassVar[DockNodeFlags]
    None_: typing.ClassVar[DockNodeFlags]
    PassthruCentralNode: typing.ClassVar[DockNodeFlags]
    __members__: typing.ClassVar[dict[str, DockNodeFlags]]
    @typing.overload
    def __eq__(self, other: DockNodeFlags) -> bool: ...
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
    def __ne__(self, other: DockNodeFlags) -> bool: ...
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

class DragDropFlags:
    """
    Members:

      None_

      SourceNoPreviewTooltip

      SourceNoDisableHover

      SourceNoHoldToOpenOthers

      SourceAllowNullID

      SourceExtern

      PayloadAutoExpire

      PayloadNoCrossContext

      PayloadNoCrossProcess

      AcceptBeforeDelivery

      AcceptNoDrawDefaultRect

      AcceptNoPreviewTooltip

      AcceptPeekOnly
    """

    AcceptBeforeDelivery: typing.ClassVar[DragDropFlags]
    AcceptNoDrawDefaultRect: typing.ClassVar[DragDropFlags]
    AcceptNoPreviewTooltip: typing.ClassVar[DragDropFlags]
    AcceptPeekOnly: typing.ClassVar[DragDropFlags]
    None_: typing.ClassVar[DragDropFlags]
    PayloadAutoExpire: typing.ClassVar[DragDropFlags]
    PayloadNoCrossContext: typing.ClassVar[DragDropFlags]
    PayloadNoCrossProcess: typing.ClassVar[DragDropFlags]
    SourceAllowNullID: typing.ClassVar[DragDropFlags]
    SourceExtern: typing.ClassVar[DragDropFlags]
    SourceNoDisableHover: typing.ClassVar[DragDropFlags]
    SourceNoHoldToOpenOthers: typing.ClassVar[DragDropFlags]
    SourceNoPreviewTooltip: typing.ClassVar[DragDropFlags]
    __members__: typing.ClassVar[dict[str, DragDropFlags]]
    @typing.overload
    def __eq__(self, other: DragDropFlags) -> bool: ...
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
    def __ne__(self, other: DragDropFlags) -> bool: ...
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

class DataType:
    """
    Members:

      S8

      U8

      S16

      U16

      S32

      U32

      S64

      U64

      Float

      Double
    """

    Double: typing.ClassVar[DataType]
    Float: typing.ClassVar[DataType]
    S16: typing.ClassVar[DataType]
    S32: typing.ClassVar[DataType]
    S64: typing.ClassVar[DataType]
    S8: typing.ClassVar[DataType]
    U16: typing.ClassVar[DataType]
    U32: typing.ClassVar[DataType]
    U64: typing.ClassVar[DataType]
    U8: typing.ClassVar[DataType]
    __members__: typing.ClassVar[dict[str, DataType]]
    @typing.overload
    def __eq__(self, other: DataType) -> bool: ...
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
    def __ne__(self, other: DataType) -> bool: ...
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

class Dir:
    """
    Members:

      None_

      Left

      Right

      Up

      Down
    """

    Down: typing.ClassVar[Dir]
    Left: typing.ClassVar[Dir]
    None_: typing.ClassVar[Dir]
    Right: typing.ClassVar[Dir]
    Up: typing.ClassVar[Dir]
    __members__: typing.ClassVar[dict[str, Dir]]
    @typing.overload
    def __eq__(self, other: Dir) -> bool: ...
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
    def __ne__(self, other: Dir) -> bool: ...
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

class SortDirection:
    """
    Members:

      None_

      Ascending

      Descending
    """

    Ascending: typing.ClassVar[SortDirection]
    Descending: typing.ClassVar[SortDirection]
    None_: typing.ClassVar[SortDirection]
    __members__: typing.ClassVar[dict[str, SortDirection]]
    @typing.overload
    def __eq__(self, other: SortDirection) -> bool: ...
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
    def __ne__(self, other: SortDirection) -> bool: ...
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

class InputFlags:
    """
    Members:

      None_

      Repeat

      RouteActive

      RouteFocused

      RouteGlobal

      RouteAlways

      RouteOverFocused

      RouteOverActive

      RouteUnlessBgFocused

      RouteFromRootWindow

      Tooltip
    """

    None_: typing.ClassVar[InputFlags]
    Repeat: typing.ClassVar[InputFlags]
    RouteActive: typing.ClassVar[InputFlags]
    RouteAlways: typing.ClassVar[InputFlags]
    RouteFocused: typing.ClassVar[InputFlags]
    RouteFromRootWindow: typing.ClassVar[InputFlags]
    RouteGlobal: typing.ClassVar[InputFlags]
    RouteOverActive: typing.ClassVar[InputFlags]
    RouteOverFocused: typing.ClassVar[InputFlags]
    RouteUnlessBgFocused: typing.ClassVar[InputFlags]
    Tooltip: typing.ClassVar[InputFlags]
    __members__: typing.ClassVar[dict[str, InputFlags]]
    @typing.overload
    def __eq__(self, other: InputFlags) -> bool: ...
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
    def __ne__(self, other: InputFlags) -> bool: ...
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

class ConfigFlags:
    """
    Members:

      None_

      NavEnableKeyboard

      NavEnableGamepad

      NavEnableSetMousePos

      NavNoCaptureKeyboard

      NoMouse

      NoMouseCursorChange

      NoKeyboard

      DockingEnable

      ViewportsEnable

      DpiEnableScaleViewports

      DpiEnableScaleFonts

      IsSRGB

      IsTouchScreen
    """

    DockingEnable: typing.ClassVar[ConfigFlags]
    DpiEnableScaleFonts: typing.ClassVar[ConfigFlags]
    DpiEnableScaleViewports: typing.ClassVar[ConfigFlags]
    IsSRGB: typing.ClassVar[ConfigFlags]
    IsTouchScreen: typing.ClassVar[ConfigFlags]
    NavEnableGamepad: typing.ClassVar[ConfigFlags]
    NavEnableKeyboard: typing.ClassVar[ConfigFlags]
    NavEnableSetMousePos: typing.ClassVar[ConfigFlags]
    NavNoCaptureKeyboard: typing.ClassVar[ConfigFlags]
    NoKeyboard: typing.ClassVar[ConfigFlags]
    NoMouse: typing.ClassVar[ConfigFlags]
    NoMouseCursorChange: typing.ClassVar[ConfigFlags]
    None_: typing.ClassVar[ConfigFlags]
    ViewportsEnable: typing.ClassVar[ConfigFlags]
    __members__: typing.ClassVar[dict[str, ConfigFlags]]
    @typing.overload
    def __eq__(self, other: ConfigFlags) -> bool: ...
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
    def __ne__(self, other: ConfigFlags) -> bool: ...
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

class BackendFlags:
    """
    Members:

      None_

      HasGamepad

      HasMouseCursors

      HasSetMousePos

      RendererHasVtxOffset

      RendererHasTextures

      PlatformHasViewports

      HasMouseHoveredViewport

      RendererHasViewports
    """

    HasGamepad: typing.ClassVar[BackendFlags]
    HasMouseCursors: typing.ClassVar[BackendFlags]
    HasMouseHoveredViewport: typing.ClassVar[BackendFlags]
    HasSetMousePos: typing.ClassVar[BackendFlags]
    None_: typing.ClassVar[BackendFlags]
    PlatformHasViewports: typing.ClassVar[BackendFlags]
    RendererHasTextures: typing.ClassVar[BackendFlags]
    RendererHasViewports: typing.ClassVar[BackendFlags]
    RendererHasVtxOffset: typing.ClassVar[BackendFlags]
    __members__: typing.ClassVar[dict[str, BackendFlags]]
    @typing.overload
    def __eq__(self, other: BackendFlags) -> bool: ...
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
    def __ne__(self, other: BackendFlags) -> bool: ...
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

      Text

      TextDisabled

      WindowBg

      ChildBg

      PopupBg

      Border

      BorderShadow

      FrameBg

      FrameBgHovered

      FrameBgActive

      TitleBg

      TitleBgActive

      TitleBgCollapsed

      MenuBarBg

      ScrollbarBg

      ScrollbarGrab

      ScrollbarGrabHovered

      ScrollbarGrabActive

      CheckMark

      SliderGrab

      SliderGrabActive

      Button

      ButtonHovered

      ButtonActive

      Header

      HeaderHovered

      HeaderActive

      Separator

      SeparatorHovered

      SeparatorActive

      ResizeGrip

      ResizeGripHovered

      ResizeGripActive

      TabHovered

      Tab

      TabSelected

      TabSelectedOverline

      TabDimmed

      TabDimmedSelected

      TabDimmedSelectedOverline

      DockingPreview

      DockingEmptyBg

      PlotLines

      PlotLinesHovered

      PlotHistogram

      PlotHistogramHovered

      TableHeaderBg

      TableBorderStrong

      TableBorderLight

      TableRowBg

      TableRowBgAlt

      TextLink

      TextSelectedBg

      DragDropTarget

      NavHighlight

      NavWindowingHighlight

      NavWindowingDimBg

      ModalWindowDimBg
    """

    Border: typing.ClassVar[Col]
    BorderShadow: typing.ClassVar[Col]
    Button: typing.ClassVar[Col]
    ButtonActive: typing.ClassVar[Col]
    ButtonHovered: typing.ClassVar[Col]
    CheckMark: typing.ClassVar[Col]
    ChildBg: typing.ClassVar[Col]
    DockingEmptyBg: typing.ClassVar[Col]
    DockingPreview: typing.ClassVar[Col]
    DragDropTarget: typing.ClassVar[Col]
    FrameBg: typing.ClassVar[Col]
    FrameBgActive: typing.ClassVar[Col]
    FrameBgHovered: typing.ClassVar[Col]
    Header: typing.ClassVar[Col]
    HeaderActive: typing.ClassVar[Col]
    HeaderHovered: typing.ClassVar[Col]
    MenuBarBg: typing.ClassVar[Col]
    ModalWindowDimBg: typing.ClassVar[Col]
    NavHighlight: typing.ClassVar[Col]
    NavWindowingDimBg: typing.ClassVar[Col]
    NavWindowingHighlight: typing.ClassVar[Col]
    PlotHistogram: typing.ClassVar[Col]
    PlotHistogramHovered: typing.ClassVar[Col]
    PlotLines: typing.ClassVar[Col]
    PlotLinesHovered: typing.ClassVar[Col]
    PopupBg: typing.ClassVar[Col]
    ResizeGrip: typing.ClassVar[Col]
    ResizeGripActive: typing.ClassVar[Col]
    ResizeGripHovered: typing.ClassVar[Col]
    ScrollbarBg: typing.ClassVar[Col]
    ScrollbarGrab: typing.ClassVar[Col]
    ScrollbarGrabActive: typing.ClassVar[Col]
    ScrollbarGrabHovered: typing.ClassVar[Col]
    Separator: typing.ClassVar[Col]
    SeparatorActive: typing.ClassVar[Col]
    SeparatorHovered: typing.ClassVar[Col]
    SliderGrab: typing.ClassVar[Col]
    SliderGrabActive: typing.ClassVar[Col]
    Tab: typing.ClassVar[Col]
    TabDimmed: typing.ClassVar[Col]
    TabDimmedSelected: typing.ClassVar[Col]
    TabDimmedSelectedOverline: typing.ClassVar[Col]
    TabHovered: typing.ClassVar[Col]
    TabSelected: typing.ClassVar[Col]
    TabSelectedOverline: typing.ClassVar[Col]
    TableBorderLight: typing.ClassVar[Col]
    TableBorderStrong: typing.ClassVar[Col]
    TableHeaderBg: typing.ClassVar[Col]
    TableRowBg: typing.ClassVar[Col]
    TableRowBgAlt: typing.ClassVar[Col]
    Text: typing.ClassVar[Col]
    TextDisabled: typing.ClassVar[Col]
    TextLink: typing.ClassVar[Col]
    TextSelectedBg: typing.ClassVar[Col]
    TitleBg: typing.ClassVar[Col]
    TitleBgActive: typing.ClassVar[Col]
    TitleBgCollapsed: typing.ClassVar[Col]
    WindowBg: typing.ClassVar[Col]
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

class StyleColors:
    @typing.overload
    def __getitem__(self, arg0: Col) -> Vec4: ...
    @typing.overload
    def __getitem__(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> Vec4: ...
    def __len__(self) -> Col: ...
    @typing.overload
    def __setitem__(self, arg0: Col, arg1: Vec4) -> None: ...
    @typing.overload
    def __setitem__(
        self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: Vec4
    ) -> None: ...

class StyleVar:
    """
    Members:

      Alpha

      DisabledAlpha

      WindowPadding

      WindowRounding

      WindowBorderSize

      WindowMinSize

      WindowTitleAlign

      ChildRounding

      ChildBorderSize

      PopupRounding

      PopupBorderSize

      FramePadding

      FrameRounding

      FrameBorderSize

      ItemSpacing

      ItemInnerSpacing

      IndentSpacing

      CellPadding

      ScrollbarSize

      ScrollbarRounding

      GrabMinSize

      GrabRounding

      TabRounding

      TabBorderSize

      TabBarBorderSize

      TableAngledHeadersAngle

      TableAngledHeadersTextAlign

      ButtonTextAlign

      SelectableTextAlign

      SeparatorTextBorderSize

      SeparatorTextAlign

      SeparatorTextPadding

      DockingSeparatorSize
    """

    Alpha: typing.ClassVar[StyleVar]
    ButtonTextAlign: typing.ClassVar[StyleVar]
    CellPadding: typing.ClassVar[StyleVar]
    ChildBorderSize: typing.ClassVar[StyleVar]
    ChildRounding: typing.ClassVar[StyleVar]
    DisabledAlpha: typing.ClassVar[StyleVar]
    DockingSeparatorSize: typing.ClassVar[StyleVar]
    FrameBorderSize: typing.ClassVar[StyleVar]
    FramePadding: typing.ClassVar[StyleVar]
    FrameRounding: typing.ClassVar[StyleVar]
    GrabMinSize: typing.ClassVar[StyleVar]
    GrabRounding: typing.ClassVar[StyleVar]
    IndentSpacing: typing.ClassVar[StyleVar]
    ItemInnerSpacing: typing.ClassVar[StyleVar]
    ItemSpacing: typing.ClassVar[StyleVar]
    PopupBorderSize: typing.ClassVar[StyleVar]
    PopupRounding: typing.ClassVar[StyleVar]
    ScrollbarRounding: typing.ClassVar[StyleVar]
    ScrollbarSize: typing.ClassVar[StyleVar]
    SelectableTextAlign: typing.ClassVar[StyleVar]
    SeparatorTextAlign: typing.ClassVar[StyleVar]
    SeparatorTextBorderSize: typing.ClassVar[StyleVar]
    SeparatorTextPadding: typing.ClassVar[StyleVar]
    TabBarBorderSize: typing.ClassVar[StyleVar]
    TabBorderSize: typing.ClassVar[StyleVar]
    TabRounding: typing.ClassVar[StyleVar]
    TableAngledHeadersAngle: typing.ClassVar[StyleVar]
    TableAngledHeadersTextAlign: typing.ClassVar[StyleVar]
    WindowBorderSize: typing.ClassVar[StyleVar]
    WindowMinSize: typing.ClassVar[StyleVar]
    WindowPadding: typing.ClassVar[StyleVar]
    WindowRounding: typing.ClassVar[StyleVar]
    WindowTitleAlign: typing.ClassVar[StyleVar]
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

class ButtonFlags:
    """
    Members:

      None_

      MouseButtonLeft

      MouseButtonRight

      MouseButtonMiddle

      MouseButtonMask
    """

    MouseButtonLeft: typing.ClassVar[ButtonFlags]
    MouseButtonMask: typing.ClassVar[ButtonFlags]
    MouseButtonMiddle: typing.ClassVar[ButtonFlags]
    MouseButtonRight: typing.ClassVar[ButtonFlags]
    None_: typing.ClassVar[ButtonFlags]
    __members__: typing.ClassVar[dict[str, ButtonFlags]]
    @typing.overload
    def __eq__(self, other: ButtonFlags) -> bool: ...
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
    def __ne__(self, other: ButtonFlags) -> bool: ...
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

class DrawFlags:
    """
    Members:

      None_

      Closed

      RoundCornersTopLeft

      RoundCornersTopRight

      RoundCornersBottomLeft

      RoundCornersBottomRight

      RoundCornersNone

      RoundCornersTop

      RoundCornersBottom

      RoundCornersLeft

      RoundCornersRight

      RoundCornersAll
    """

    Closed: typing.ClassVar[DrawFlags]
    None_: typing.ClassVar[DrawFlags]
    RoundCornersAll: typing.ClassVar[DrawFlags]
    RoundCornersBottom: typing.ClassVar[DrawFlags]
    RoundCornersBottomLeft: typing.ClassVar[DrawFlags]
    RoundCornersBottomRight: typing.ClassVar[DrawFlags]
    RoundCornersLeft: typing.ClassVar[DrawFlags]
    RoundCornersNone: typing.ClassVar[DrawFlags]
    RoundCornersRight: typing.ClassVar[DrawFlags]
    RoundCornersTop: typing.ClassVar[DrawFlags]
    RoundCornersTopLeft: typing.ClassVar[DrawFlags]
    RoundCornersTopRight: typing.ClassVar[DrawFlags]
    __members__: typing.ClassVar[dict[str, DrawFlags]]
    @typing.overload
    def __eq__(self, other: DrawFlags) -> bool: ...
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
    def __ne__(self, other: DrawFlags) -> bool: ...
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

class ColorEditFlags:
    """
    Members:

      None_

      NoAlpha

      NoPicker

      NoOptions

      NoSmallPreview

      NoInputs

      NoTooltip

      NoLabel

      NoSidePreview

      NoDragDrop

      NoBorder

      AlphaBar

      AlphaPreview

      AlphaPreviewHalf

      HDR

      DisplayRGB

      DisplayHSV

      DisplayHex

      Uint8

      Float

      PickerHueBar

      PickerHueWheel

      InputRGB

      InputHSV

      DefaultOptions

      DisplayMask

      DataTypeMask

      PickerMask

      InputMask
    """

    AlphaBar: typing.ClassVar[ColorEditFlags]
    AlphaPreview: typing.ClassVar[ColorEditFlags]
    AlphaPreviewHalf: typing.ClassVar[ColorEditFlags]
    DataTypeMask: typing.ClassVar[ColorEditFlags]
    DefaultOptions: typing.ClassVar[ColorEditFlags]
    DisplayHSV: typing.ClassVar[ColorEditFlags]
    DisplayHex: typing.ClassVar[ColorEditFlags]
    DisplayMask: typing.ClassVar[ColorEditFlags]
    DisplayRGB: typing.ClassVar[ColorEditFlags]
    Float: typing.ClassVar[ColorEditFlags]
    HDR: typing.ClassVar[ColorEditFlags]
    InputHSV: typing.ClassVar[ColorEditFlags]
    InputMask: typing.ClassVar[ColorEditFlags]
    InputRGB: typing.ClassVar[ColorEditFlags]
    NoAlpha: typing.ClassVar[ColorEditFlags]
    NoBorder: typing.ClassVar[ColorEditFlags]
    NoDragDrop: typing.ClassVar[ColorEditFlags]
    NoInputs: typing.ClassVar[ColorEditFlags]
    NoLabel: typing.ClassVar[ColorEditFlags]
    NoOptions: typing.ClassVar[ColorEditFlags]
    NoPicker: typing.ClassVar[ColorEditFlags]
    NoSidePreview: typing.ClassVar[ColorEditFlags]
    NoSmallPreview: typing.ClassVar[ColorEditFlags]
    NoTooltip: typing.ClassVar[ColorEditFlags]
    None_: typing.ClassVar[ColorEditFlags]
    PickerHueBar: typing.ClassVar[ColorEditFlags]
    PickerHueWheel: typing.ClassVar[ColorEditFlags]
    PickerMask: typing.ClassVar[ColorEditFlags]
    Uint8: typing.ClassVar[ColorEditFlags]
    __members__: typing.ClassVar[dict[str, ColorEditFlags]]
    @typing.overload
    def __eq__(self, other: ColorEditFlags) -> bool: ...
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
    def __ne__(self, other: ColorEditFlags) -> bool: ...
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

class SliderFlags:
    """
    Members:

      None_

      AlwaysClamp

      Logarithmic

      NoRoundToFormat

      NoInput

      WrapAround

      InvalidMask
    """

    AlwaysClamp: typing.ClassVar[SliderFlags]
    InvalidMask: typing.ClassVar[SliderFlags]
    Logarithmic: typing.ClassVar[SliderFlags]
    NoInput: typing.ClassVar[SliderFlags]
    NoRoundToFormat: typing.ClassVar[SliderFlags]
    None_: typing.ClassVar[SliderFlags]
    WrapAround: typing.ClassVar[SliderFlags]
    __members__: typing.ClassVar[dict[str, SliderFlags]]
    @typing.overload
    def __eq__(self, other: SliderFlags) -> bool: ...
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
    def __ne__(self, other: SliderFlags) -> bool: ...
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

class MouseButton:
    """
    Members:

      Left

      Right

      Middle
    """

    Left: typing.ClassVar[MouseButton]
    Middle: typing.ClassVar[MouseButton]
    Right: typing.ClassVar[MouseButton]
    __members__: typing.ClassVar[dict[str, MouseButton]]
    @typing.overload
    def __eq__(self, other: MouseButton) -> bool: ...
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
    def __ne__(self, other: MouseButton) -> bool: ...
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

class MouseCursor:
    """
    Members:

      None_

      Arrow

      TextInput

      ResizeAll

      ResizeNS

      ResizeEW

      ResizeNESW

      ResizeNWSE

      Hand

      Wait

      Progress

      NotAllowed
    """

    Arrow: typing.ClassVar[MouseCursor]
    Hand: typing.ClassVar[MouseCursor]
    None_: typing.ClassVar[MouseCursor]
    NotAllowed: typing.ClassVar[MouseCursor]
    Progress: typing.ClassVar[MouseCursor]
    ResizeAll: typing.ClassVar[MouseCursor]
    ResizeEW: typing.ClassVar[MouseCursor]
    ResizeNESW: typing.ClassVar[MouseCursor]
    ResizeNS: typing.ClassVar[MouseCursor]
    ResizeNWSE: typing.ClassVar[MouseCursor]
    TextInput: typing.ClassVar[MouseCursor]
    Wait: typing.ClassVar[MouseCursor]
    __members__: typing.ClassVar[dict[str, MouseCursor]]
    @typing.overload
    def __eq__(self, other: MouseCursor) -> bool: ...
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
    def __ne__(self, other: MouseCursor) -> bool: ...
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

class MouseSource:
    """
    Members:

      Mouse

      TouchScreen

      Pen
    """

    Mouse: typing.ClassVar[MouseSource]
    Pen: typing.ClassVar[MouseSource]
    TouchScreen: typing.ClassVar[MouseSource]
    __members__: typing.ClassVar[dict[str, MouseSource]]
    @typing.overload
    def __eq__(self, other: MouseSource) -> bool: ...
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
    def __ne__(self, other: MouseSource) -> bool: ...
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

      FirstUseEver

      Appearing
    """

    Always: typing.ClassVar[Cond]
    Appearing: typing.ClassVar[Cond]
    FirstUseEver: typing.ClassVar[Cond]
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

class TableFlags:
    """
    Members:

      None_

      Resizable

      Reorderable

      Hideable

      Sortable

      NoSavedSettings

      ContextMenuInBody

      RowBg

      BordersInnerH

      BordersOuterH

      BordersInnerV

      BordersOuterV

      BordersH

      BordersV

      BordersInner

      BordersOuter

      Borders

      NoBordersInBody

      NoBordersInBodyUntilResize

      SizingFixedFit

      SizingFixedSame

      SizingStretchProp

      SizingStretchSame

      NoHostExtendX

      NoHostExtendY

      NoKeepColumnsVisible

      PreciseWidths

      NoClip

      PadOuterX

      NoPadOuterX

      NoPadInnerX

      ScrollX

      ScrollY

      SortMulti

      SortTristate

      HighlightHoveredColumn

      SizingMask
    """

    Borders: typing.ClassVar[TableFlags]
    BordersH: typing.ClassVar[TableFlags]
    BordersInner: typing.ClassVar[TableFlags]
    BordersInnerH: typing.ClassVar[TableFlags]
    BordersInnerV: typing.ClassVar[TableFlags]
    BordersOuter: typing.ClassVar[TableFlags]
    BordersOuterH: typing.ClassVar[TableFlags]
    BordersOuterV: typing.ClassVar[TableFlags]
    BordersV: typing.ClassVar[TableFlags]
    ContextMenuInBody: typing.ClassVar[TableFlags]
    Hideable: typing.ClassVar[TableFlags]
    HighlightHoveredColumn: typing.ClassVar[TableFlags]
    NoBordersInBody: typing.ClassVar[TableFlags]
    NoBordersInBodyUntilResize: typing.ClassVar[TableFlags]
    NoClip: typing.ClassVar[TableFlags]
    NoHostExtendX: typing.ClassVar[TableFlags]
    NoHostExtendY: typing.ClassVar[TableFlags]
    NoKeepColumnsVisible: typing.ClassVar[TableFlags]
    NoPadInnerX: typing.ClassVar[TableFlags]
    NoPadOuterX: typing.ClassVar[TableFlags]
    NoSavedSettings: typing.ClassVar[TableFlags]
    None_: typing.ClassVar[TableFlags]
    PadOuterX: typing.ClassVar[TableFlags]
    PreciseWidths: typing.ClassVar[TableFlags]
    Reorderable: typing.ClassVar[TableFlags]
    Resizable: typing.ClassVar[TableFlags]
    RowBg: typing.ClassVar[TableFlags]
    ScrollX: typing.ClassVar[TableFlags]
    ScrollY: typing.ClassVar[TableFlags]
    SizingFixedFit: typing.ClassVar[TableFlags]
    SizingFixedSame: typing.ClassVar[TableFlags]
    SizingMask: typing.ClassVar[TableFlags]
    SizingStretchProp: typing.ClassVar[TableFlags]
    SizingStretchSame: typing.ClassVar[TableFlags]
    SortMulti: typing.ClassVar[TableFlags]
    SortTristate: typing.ClassVar[TableFlags]
    Sortable: typing.ClassVar[TableFlags]
    __members__: typing.ClassVar[dict[str, TableFlags]]
    @typing.overload
    def __eq__(self, other: TableFlags) -> bool: ...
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
    def __ne__(self, other: TableFlags) -> bool: ...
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

class TableColumnFlags:
    """
    Members:

      None_

      Disabled

      DefaultHide

      DefaultSort

      WidthStretch

      WidthFixed

      NoResize

      NoReorder

      NoHide

      NoClip

      NoSort

      NoSortAscending

      NoSortDescending

      NoHeaderLabel

      NoHeaderWidth

      PreferSortAscending

      PreferSortDescending

      IndentEnable

      IndentDisable

      AngledHeader

      IsEnabled

      IsVisible

      IsSorted

      IsHovered

      WidthMask

      IndentMask

      StatusMask

      NoDirectResize
    """

    AngledHeader: typing.ClassVar[TableColumnFlags]
    DefaultHide: typing.ClassVar[TableColumnFlags]
    DefaultSort: typing.ClassVar[TableColumnFlags]
    Disabled: typing.ClassVar[TableColumnFlags]
    IndentDisable: typing.ClassVar[TableColumnFlags]
    IndentEnable: typing.ClassVar[TableColumnFlags]
    IndentMask: typing.ClassVar[TableColumnFlags]
    IsEnabled: typing.ClassVar[TableColumnFlags]
    IsHovered: typing.ClassVar[TableColumnFlags]
    IsSorted: typing.ClassVar[TableColumnFlags]
    IsVisible: typing.ClassVar[TableColumnFlags]
    NoClip: typing.ClassVar[TableColumnFlags]
    NoDirectResize: typing.ClassVar[TableColumnFlags]
    NoHeaderLabel: typing.ClassVar[TableColumnFlags]
    NoHeaderWidth: typing.ClassVar[TableColumnFlags]
    NoHide: typing.ClassVar[TableColumnFlags]
    NoReorder: typing.ClassVar[TableColumnFlags]
    NoResize: typing.ClassVar[TableColumnFlags]
    NoSort: typing.ClassVar[TableColumnFlags]
    NoSortAscending: typing.ClassVar[TableColumnFlags]
    NoSortDescending: typing.ClassVar[TableColumnFlags]
    None_: typing.ClassVar[TableColumnFlags]
    PreferSortAscending: typing.ClassVar[TableColumnFlags]
    PreferSortDescending: typing.ClassVar[TableColumnFlags]
    StatusMask: typing.ClassVar[TableColumnFlags]
    WidthFixed: typing.ClassVar[TableColumnFlags]
    WidthMask: typing.ClassVar[TableColumnFlags]
    WidthStretch: typing.ClassVar[TableColumnFlags]
    __members__: typing.ClassVar[dict[str, TableColumnFlags]]
    @typing.overload
    def __eq__(self, other: TableColumnFlags) -> bool: ...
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
    def __ne__(self, other: TableColumnFlags) -> bool: ...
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

class TableRowFlags:
    """
    Members:

      None_

      Headers
    """

    Headers: typing.ClassVar[TableRowFlags]
    None_: typing.ClassVar[TableRowFlags]
    __members__: typing.ClassVar[dict[str, TableRowFlags]]
    @typing.overload
    def __eq__(self, other: TableRowFlags) -> bool: ...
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
    def __ne__(self, other: TableRowFlags) -> bool: ...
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

class TableBgTarget:
    """
    Members:

      None_

      RowBg0

      RowBg1

      CellBg
    """

    CellBg: typing.ClassVar[TableBgTarget]
    None_: typing.ClassVar[TableBgTarget]
    RowBg0: typing.ClassVar[TableBgTarget]
    RowBg1: typing.ClassVar[TableBgTarget]
    __members__: typing.ClassVar[dict[str, TableBgTarget]]
    @typing.overload
    def __eq__(self, other: TableBgTarget) -> bool: ...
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
    def __ne__(self, other: TableBgTarget) -> bool: ...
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

class Key:
    """
    Members:

      None_

      Tab

      LeftArrow

      RightArrow

      UpArrow

      DownArrow

      PageUp

      PageDown

      Home

      End

      Insert

      Delete

      Backspace

      Space

      Enter

      Escape

      LeftCtrl

      LeftShift

      LeftAlt

      LeftSuper

      RightCtrl

      RightShift

      RightAlt

      RightSuper

      Menu

      N0

      N1

      N2

      N3

      N4

      N5

      N6

      N7

      N8

      N9

      A

      B

      C

      D

      E

      F

      G

      H

      I

      J

      K

      L

      M

      N

      O

      P

      Q

      R

      S

      T

      U

      V

      W

      X

      Y

      Z

      F1

      F2

      F3

      F4

      F5

      F6

      F7

      F8

      F9

      F10

      F11

      F12

      F13

      F14

      F15

      F16

      F17

      F18

      F19

      F20

      F21

      F22

      F23

      F24

      Apostrophe

      Comma

      Minus

      Period

      Slash

      Semicolon

      Equal

      LeftBracket

      Backslash

      RightBracket

      GraveAccent

      CapsLock

      ScrollLock

      NumLock

      PrintScreen

      Pause

      Keypad0

      Keypad1

      Keypad2

      Keypad3

      Keypad4

      Keypad5

      Keypad6

      Keypad7

      Keypad8

      Keypad9

      KeypadDecimal

      KeypadDivide

      KeypadMultiply

      KeypadSubtract

      KeypadAdd

      KeypadEnter

      KeypadEqual

      AppBack

      AppForward

      GamepadStart

      GamepadBack

      GamepadFaceLeft

      GamepadFaceRight

      GamepadFaceUp

      GamepadFaceDown

      GamepadDpadLeft

      GamepadDpadRight

      GamepadDpadUp

      GamepadDpadDown

      GamepadL1

      GamepadR1

      GamepadL2

      GamepadR2

      GamepadL3

      GamepadR3

      GamepadLStickLeft

      GamepadLStickRight

      GamepadLStickUp

      GamepadLStickDown

      GamepadRStickLeft

      GamepadRStickRight

      GamepadRStickUp

      GamepadRStickDown

      MouseLeft

      MouseRight

      MouseMiddle

      MouseX1

      MouseX2

      MouseWheelX

      MouseWheelY

      ReservedForModCtrl

      ReservedForModShift

      ReservedForModAlt

      ReservedForModSuper

      Ctrl

      Shift

      Alt

      Super

      Mask
    """

    A: typing.ClassVar[Key]
    Alt: typing.ClassVar[Key]
    Apostrophe: typing.ClassVar[Key]
    AppBack: typing.ClassVar[Key]
    AppForward: typing.ClassVar[Key]
    B: typing.ClassVar[Key]
    Backslash: typing.ClassVar[Key]
    Backspace: typing.ClassVar[Key]
    C: typing.ClassVar[Key]
    CapsLock: typing.ClassVar[Key]
    Comma: typing.ClassVar[Key]
    Ctrl: typing.ClassVar[Key]
    D: typing.ClassVar[Key]
    Delete: typing.ClassVar[Key]
    DownArrow: typing.ClassVar[Key]
    E: typing.ClassVar[Key]
    End: typing.ClassVar[Key]
    Enter: typing.ClassVar[Key]
    Equal: typing.ClassVar[Key]
    Escape: typing.ClassVar[Key]
    F: typing.ClassVar[Key]
    F1: typing.ClassVar[Key]
    F10: typing.ClassVar[Key]
    F11: typing.ClassVar[Key]
    F12: typing.ClassVar[Key]
    F13: typing.ClassVar[Key]
    F14: typing.ClassVar[Key]
    F15: typing.ClassVar[Key]
    F16: typing.ClassVar[Key]
    F17: typing.ClassVar[Key]
    F18: typing.ClassVar[Key]
    F19: typing.ClassVar[Key]
    F2: typing.ClassVar[Key]
    F20: typing.ClassVar[Key]
    F21: typing.ClassVar[Key]
    F22: typing.ClassVar[Key]
    F23: typing.ClassVar[Key]
    F24: typing.ClassVar[Key]
    F3: typing.ClassVar[Key]
    F4: typing.ClassVar[Key]
    F5: typing.ClassVar[Key]
    F6: typing.ClassVar[Key]
    F7: typing.ClassVar[Key]
    F8: typing.ClassVar[Key]
    F9: typing.ClassVar[Key]
    G: typing.ClassVar[Key]
    GamepadBack: typing.ClassVar[Key]
    GamepadDpadDown: typing.ClassVar[Key]
    GamepadDpadLeft: typing.ClassVar[Key]
    GamepadDpadRight: typing.ClassVar[Key]
    GamepadDpadUp: typing.ClassVar[Key]
    GamepadFaceDown: typing.ClassVar[Key]
    GamepadFaceLeft: typing.ClassVar[Key]
    GamepadFaceRight: typing.ClassVar[Key]
    GamepadFaceUp: typing.ClassVar[Key]
    GamepadL1: typing.ClassVar[Key]
    GamepadL2: typing.ClassVar[Key]
    GamepadL3: typing.ClassVar[Key]
    GamepadLStickDown: typing.ClassVar[Key]
    GamepadLStickLeft: typing.ClassVar[Key]
    GamepadLStickRight: typing.ClassVar[Key]
    GamepadLStickUp: typing.ClassVar[Key]
    GamepadR1: typing.ClassVar[Key]
    GamepadR2: typing.ClassVar[Key]
    GamepadR3: typing.ClassVar[Key]
    GamepadRStickDown: typing.ClassVar[Key]
    GamepadRStickLeft: typing.ClassVar[Key]
    GamepadRStickRight: typing.ClassVar[Key]
    GamepadRStickUp: typing.ClassVar[Key]
    GamepadStart: typing.ClassVar[Key]
    GraveAccent: typing.ClassVar[Key]
    H: typing.ClassVar[Key]
    Home: typing.ClassVar[Key]
    I: typing.ClassVar[Key]
    Insert: typing.ClassVar[Key]
    J: typing.ClassVar[Key]
    K: typing.ClassVar[Key]
    Keypad0: typing.ClassVar[Key]
    Keypad1: typing.ClassVar[Key]
    Keypad2: typing.ClassVar[Key]
    Keypad3: typing.ClassVar[Key]
    Keypad4: typing.ClassVar[Key]
    Keypad5: typing.ClassVar[Key]
    Keypad6: typing.ClassVar[Key]
    Keypad7: typing.ClassVar[Key]
    Keypad8: typing.ClassVar[Key]
    Keypad9: typing.ClassVar[Key]
    KeypadAdd: typing.ClassVar[Key]
    KeypadDecimal: typing.ClassVar[Key]
    KeypadDivide: typing.ClassVar[Key]
    KeypadEnter: typing.ClassVar[Key]
    KeypadEqual: typing.ClassVar[Key]
    KeypadMultiply: typing.ClassVar[Key]
    KeypadSubtract: typing.ClassVar[Key]
    L: typing.ClassVar[Key]
    LeftAlt: typing.ClassVar[Key]
    LeftArrow: typing.ClassVar[Key]
    LeftBracket: typing.ClassVar[Key]
    LeftCtrl: typing.ClassVar[Key]
    LeftShift: typing.ClassVar[Key]
    LeftSuper: typing.ClassVar[Key]
    M: typing.ClassVar[Key]
    Mask: typing.ClassVar[Key]
    Menu: typing.ClassVar[Key]
    Minus: typing.ClassVar[Key]
    MouseLeft: typing.ClassVar[Key]
    MouseMiddle: typing.ClassVar[Key]
    MouseRight: typing.ClassVar[Key]
    MouseWheelX: typing.ClassVar[Key]
    MouseWheelY: typing.ClassVar[Key]
    MouseX1: typing.ClassVar[Key]
    MouseX2: typing.ClassVar[Key]
    N: typing.ClassVar[Key]
    N0: typing.ClassVar[Key]
    N1: typing.ClassVar[Key]
    N2: typing.ClassVar[Key]
    N3: typing.ClassVar[Key]
    N4: typing.ClassVar[Key]
    N5: typing.ClassVar[Key]
    N6: typing.ClassVar[Key]
    N7: typing.ClassVar[Key]
    N8: typing.ClassVar[Key]
    N9: typing.ClassVar[Key]
    None_: typing.ClassVar[Key]
    NumLock: typing.ClassVar[Key]
    O: typing.ClassVar[Key]
    P: typing.ClassVar[Key]
    PageDown: typing.ClassVar[Key]
    PageUp: typing.ClassVar[Key]
    Pause: typing.ClassVar[Key]
    Period: typing.ClassVar[Key]
    PrintScreen: typing.ClassVar[Key]
    Q: typing.ClassVar[Key]
    R: typing.ClassVar[Key]
    ReservedForModAlt: typing.ClassVar[Key]
    ReservedForModCtrl: typing.ClassVar[Key]
    ReservedForModShift: typing.ClassVar[Key]
    ReservedForModSuper: typing.ClassVar[Key]
    RightAlt: typing.ClassVar[Key]
    RightArrow: typing.ClassVar[Key]
    RightBracket: typing.ClassVar[Key]
    RightCtrl: typing.ClassVar[Key]
    RightShift: typing.ClassVar[Key]
    RightSuper: typing.ClassVar[Key]
    S: typing.ClassVar[Key]
    ScrollLock: typing.ClassVar[Key]
    Semicolon: typing.ClassVar[Key]
    Shift: typing.ClassVar[Key]
    Slash: typing.ClassVar[Key]
    Space: typing.ClassVar[Key]
    Super: typing.ClassVar[Key]
    T: typing.ClassVar[Key]
    Tab: typing.ClassVar[Key]
    U: typing.ClassVar[Key]
    UpArrow: typing.ClassVar[Key]
    V: typing.ClassVar[Key]
    W: typing.ClassVar[Key]
    X: typing.ClassVar[Key]
    Y: typing.ClassVar[Key]
    Z: typing.ClassVar[Key]
    __members__: typing.ClassVar[dict[str, Key]]
    @typing.overload
    def __eq__(self, other: Key) -> bool: ...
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
    def __ne__(self, other: Key) -> bool: ...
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

def AlignTextToFramePadding() -> None: ...
def ArrowButton(str_id: str, dir: Dir) -> bool: ...
def Begin(
    name: str,
    p_open: bool | None = None,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, bool]: ...
def BeginChild(
    str_id: str,
    size: Vec2 = ...,
    child_flags: typing.SupportsInt | typing.SupportsIndex = 0,
    window_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginChildId(
    id: typing.SupportsInt | typing.SupportsIndex,
    size: Vec2 = ...,
    child_flags: typing.SupportsInt | typing.SupportsIndex = 0,
    window_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginCombo(
    label: str, preview_value: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def BeginDisabled(disabled: bool = True) -> None: ...
def BeginGroup() -> None: ...
def BeginItemTooltip() -> bool: ...
def BeginListBox(label: str, size: Vec2 = ...) -> bool: ...
def BeginMainMenuBar() -> bool: ...
def BeginMenu(label: str, enabled: bool = True) -> bool: ...
def BeginMenuBar() -> bool: ...
def BeginPopup(
    str_id: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def BeginPopupContextItem(
    str_id: str | None = None,
    popup_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginPopupContextVoid(
    str_id: str | None = None,
    popup_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginPopupContextWindow(
    str_id: str | None = None,
    popup_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def BeginPopupModal(
    name: str,
    p_open: bool | None = None,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, bool]: ...
def BeginTabBar(
    str_id: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
@typing.overload
def BeginTabItem(
    label: str,
    p_open: bool | None,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, bool]: ...
@typing.overload
def BeginTabItem(
    label: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def BeginTable(
    str_id: str,
    columns: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    outer_size: Vec2 = ...,
    inner_width: typing.SupportsFloat | typing.SupportsIndex = 0.0,
) -> bool: ...
def BeginTooltip() -> bool: ...
def Bullet() -> None: ...
def BulletText(txt: str) -> None: ...
def Button(label: str, size: Vec2 = ...) -> bool: ...
def CalcItemWidth() -> float: ...
def CalcTextSize(
    text: str,
    text_end: None | None = None,
    hide_text_after_double_hash: bool = False,
    wrap_width: typing.SupportsFloat | typing.SupportsIndex = -1.0,
) -> Vec2: ...
def Checkbox(label: str, v: bool) -> tuple[bool, bool]: ...
def CloseCurrentPopup() -> None: ...
def CollapsingHeader(
    label: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def CollapsingHeader2(
    label: str,
    p_visible: bool | None,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, bool]: ...
def ColorButton(
    desc_id: str,
    col: Vec4,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    size: Vec2 = ...,
) -> bool: ...
def ColorConvertFloat4ToU32(in_: Vec4, /) -> int: ...
def ColorConvertHSVtoRGB(
    h: typing.SupportsFloat | typing.SupportsIndex,
    s: typing.SupportsFloat | typing.SupportsIndex,
    v: typing.SupportsFloat | typing.SupportsIndex,
) -> tuple[float, float, float]: ...
def ColorConvertRGBtoHSV(
    r: typing.SupportsFloat | typing.SupportsIndex,
    g: typing.SupportsFloat | typing.SupportsIndex,
    b: typing.SupportsFloat | typing.SupportsIndex,
) -> tuple[float, float, float]: ...
def ColorConvertU32ToFloat4(
    in_: typing.SupportsInt | typing.SupportsIndex, /
) -> Vec4: ...
def ColorEdit3(
    label: str,
    col: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def ColorEdit4(
    label: str,
    col: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def ColorPicker3(
    label: str,
    col: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def ColorPicker4(
    label: str,
    col: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    ref_col: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]
    | None = None,
) -> tuple[bool, list[float]]: ...
def Columns(
    count: typing.SupportsInt | typing.SupportsIndex = 1,
    id: str | None = None,
    border: bool = True,
) -> None: ...
def Combo(
    label: str,
    current_item: typing.SupportsInt | typing.SupportsIndex,
    items: collections.abc.Sequence[str],
    popup_max_height_in_items: typing.SupportsInt | typing.SupportsIndex = -1,
) -> tuple[bool, int]: ...
def ComboStr(
    label: str,
    current_item: typing.SupportsInt | typing.SupportsIndex,
    items_separated_by_zeros: str,
    popup_max_height_in_items: typing.SupportsInt | typing.SupportsIndex = -1,
) -> tuple[bool, int]: ...
def CreateContext() -> int:
    """
    Creates a context and makes it current; returns its handle.
    """

def DestroyContext(ptr: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
    """
    Destroys the given context (0: the current one).
    """

def DockBuilderAddNode(
    node_id: typing.SupportsInt | typing.SupportsIndex = 0,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> int: ...
def DockBuilderDockWindow(
    window_name: str, node_id: typing.SupportsInt | typing.SupportsIndex
) -> None: ...
def DockBuilderFinish(node_id: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def DockBuilderGetNode(node_id: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def DockBuilderRemoveNode(
    node_id: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def DockBuilderSetNodeSize(
    node_id: typing.SupportsInt | typing.SupportsIndex, size: Vec2
) -> None: ...
def DockBuilderSplitNode(
    id: typing.SupportsInt | typing.SupportsIndex,
    split_dir: Dir,
    size_ratio_for_node_at_dir: typing.SupportsFloat | typing.SupportsIndex,
) -> tuple[int, int]: ...
def DockSpace(
    id: typing.SupportsInt | typing.SupportsIndex,
    size: Vec2 = ...,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> int: ...
def DockSpaceOverMainViewport(
    id: typing.SupportsInt | typing.SupportsIndex = 0,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> int: ...
def DragFloat(
    label: str,
    v: typing.SupportsFloat | typing.SupportsIndex,
    v_speed: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    v_min: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    v_max: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float]: ...
def DragFloatN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    v_speed: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    v_min: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    v_max: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def DragInt(
    label: str,
    v: typing.SupportsInt | typing.SupportsIndex,
    v_speed: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    v_min: typing.SupportsInt | typing.SupportsIndex = 0,
    v_max: typing.SupportsInt | typing.SupportsIndex = 0,
    format: str = "%d",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, int]: ...
def DragIntN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
    v_speed: typing.SupportsFloat | typing.SupportsIndex = 1.0,
    v_min: typing.SupportsInt | typing.SupportsIndex = 0,
    v_max: typing.SupportsInt | typing.SupportsIndex = 0,
    format: str = "%d",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[int]]: ...
def Dummy(size: Vec2) -> None: ...
def End() -> None: ...
def EndChild() -> None: ...
def EndCombo() -> None: ...
def EndDisabled() -> None: ...
def EndFrame() -> None: ...
def EndGroup() -> None: ...
def EndListBox() -> None: ...
def EndMainMenuBar() -> None: ...
def EndMenu() -> None: ...
def EndMenuBar() -> None: ...
def EndPopup() -> None: ...
def EndTabBar() -> None: ...
def EndTabItem() -> None: ...
def EndTable() -> None: ...
def EndTooltip() -> None: ...
def GetBackgroundDrawList() -> DrawList: ...
def GetClipboardText() -> str: ...
@typing.overload
def GetColorU32(
    idx: Col, alpha_mul: typing.SupportsFloat | typing.SupportsIndex = 1.0
) -> int: ...
@typing.overload
def GetColorU32(col: Vec4) -> int: ...
@typing.overload
def GetColorU32(
    col: typing.SupportsInt | typing.SupportsIndex,
    alpha_mul: typing.SupportsFloat | typing.SupportsIndex = 1.0,
) -> int: ...
def GetColumnIndex() -> int: ...
def GetColumnOffset(
    column_index: typing.SupportsInt | typing.SupportsIndex = -1,
) -> float: ...
def GetColumnWidth(
    column_index: typing.SupportsInt | typing.SupportsIndex = -1,
) -> float: ...
def GetColumnsCount() -> int: ...
def GetContentRegionAvail() -> Vec2: ...
def GetContentRegionMax() -> Vec2: ...
def GetCurrentContext() -> int: ...
def GetCursorPos() -> Vec2: ...
def GetCursorPosX() -> float: ...
def GetCursorPosY() -> float: ...
def GetCursorScreenPos() -> Vec2: ...
def GetCursorStartPos() -> Vec2: ...
def GetFontSize() -> float: ...
def GetFontTexUvWhitePixel() -> Vec2: ...
def GetForegroundDrawList() -> DrawList: ...
def GetFrameCount() -> int: ...
def GetFrameHeight() -> float: ...
def GetFrameHeightWithSpacing() -> float: ...
def GetID(str_id: str) -> int: ...
def GetIO() -> IO: ...
def GetItemID() -> int: ...
def GetItemRectMax() -> Vec2: ...
def GetItemRectMin() -> Vec2: ...
def GetItemRectSize() -> Vec2: ...
def GetKeyName(key: Key) -> str: ...
def GetKeyPressedAmount(
    key: Key,
    repeat_delay: typing.SupportsFloat | typing.SupportsIndex,
    rate: typing.SupportsFloat | typing.SupportsIndex,
) -> int: ...
def GetMouseClickedCount(button: typing.SupportsInt | typing.SupportsIndex) -> int: ...
def GetMouseCursor() -> int: ...
def GetMouseDragDelta(
    button: typing.SupportsInt | typing.SupportsIndex = 0,
    lock_threshold: typing.SupportsFloat | typing.SupportsIndex = -1.0,
) -> Vec2: ...
def GetMousePos() -> Vec2: ...
def GetMousePosOnOpeningCurrentPopup() -> Vec2: ...
def GetScrollMaxX() -> float: ...
def GetScrollMaxY() -> float: ...
def GetScrollX() -> float: ...
def GetScrollY() -> float: ...
def GetStyle() -> Style: ...
def GetStyleColorVec4(idx: typing.SupportsInt | typing.SupportsIndex) -> Vec4: ...
def GetTextLineHeight() -> float: ...
def GetTextLineHeightWithSpacing() -> float: ...
def GetTime() -> float: ...
def GetTreeNodeToLabelSpacing() -> float: ...
def GetWindowContentRegionMax() -> Vec2: ...
def GetWindowContentRegionMin() -> Vec2: ...
def GetWindowDockID() -> int: ...
def GetWindowDpiScale() -> float: ...
def GetWindowDrawList() -> DrawList: ...
def GetWindowHeight() -> float: ...
def GetWindowPos() -> Vec2: ...
def GetWindowSize() -> Vec2: ...
def GetWindowWidth() -> float: ...
def Image(
    user_texture_id: typing.SupportsInt | typing.SupportsIndex,
    image_size: Vec2,
    uv0: Vec2 = ...,
    uv1: Vec2 = ...,
    tint_col: Vec4 = ...,
    border_col: Vec4 = ...,
) -> None: ...
def ImageButton(
    str_id: str,
    user_texture_id: typing.SupportsInt | typing.SupportsIndex,
    image_size: Vec2,
    uv0: Vec2 = ...,
    uv1: Vec2 = ...,
    bg_col: Vec4 = ...,
    tint_col: Vec4 = ...,
) -> bool: ...
def Indent(indent_w: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None: ...
def InputDouble(
    label: str,
    v: typing.SupportsFloat | typing.SupportsIndex,
    step: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    step_fast: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    format: str = "%.6f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float]: ...
def InputFloat(
    label: str,
    v: typing.SupportsFloat | typing.SupportsIndex,
    step: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    step_fast: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float]: ...
def InputFloatN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def InputInt(
    label: str,
    v: typing.SupportsInt | typing.SupportsIndex,
    step: typing.SupportsInt | typing.SupportsIndex = 1,
    step_fast: typing.SupportsInt | typing.SupportsIndex = 100,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, int]: ...
def InputIntN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[int]]: ...
def InputText(
    label: str, text: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> tuple[bool, str]: ...
def InputTextMultiline(
    label: str,
    text: str,
    size: Vec2 = ...,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, str]: ...
def InputTextWithHint(
    label: str,
    hint: str,
    text: str,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, str]: ...
def InvisibleButton(
    str_id: str, size: Vec2, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def IsAnyItemActive() -> bool: ...
def IsAnyItemFocused() -> bool: ...
def IsAnyItemHovered() -> bool: ...
def IsAnyMouseDown() -> bool: ...
def IsItemActivated() -> bool: ...
def IsItemActive() -> bool: ...
def IsItemClicked(
    mouse_button: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def IsItemDeactivated() -> bool: ...
def IsItemDeactivatedAfterEdit() -> bool: ...
def IsItemEdited() -> bool: ...
def IsItemFocused() -> bool: ...
def IsItemHovered(flags: typing.SupportsInt | typing.SupportsIndex = 0) -> bool: ...
def IsItemToggledOpen() -> bool: ...
def IsItemVisible() -> bool: ...
def IsKeyChordPressed(key_chord: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def IsKeyDown(key: Key) -> bool: ...
def IsKeyPressed(key: Key, repeat: bool = True) -> bool: ...
def IsKeyReleased(key: Key) -> bool: ...
def IsMouseClicked(
    button: typing.SupportsInt | typing.SupportsIndex, repeat: bool = False
) -> bool: ...
def IsMouseDoubleClicked(button: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def IsMouseDown(button: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def IsMouseDragging(
    button: typing.SupportsInt | typing.SupportsIndex,
    lock_threshold: typing.SupportsFloat | typing.SupportsIndex = -1.0,
) -> bool: ...
def IsMouseHoveringRect(r_min: Vec2, r_max: Vec2, clip: bool = True) -> bool: ...
def IsMousePosValid(mouse_pos: Vec2 | None = None) -> bool: ...
def IsMouseReleased(button: typing.SupportsInt | typing.SupportsIndex) -> bool: ...
def IsPopupOpen(
    str_id: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
@typing.overload
def IsRectVisible(size: Vec2) -> bool: ...
@typing.overload
def IsRectVisible(rect_min: Vec2, rect_max: Vec2) -> bool: ...
def IsWindowAppearing() -> bool: ...
def IsWindowCollapsed() -> bool: ...
def IsWindowDocked() -> bool: ...
def IsWindowFocused(flags: typing.SupportsInt | typing.SupportsIndex = 0) -> bool: ...
def IsWindowHovered(flags: typing.SupportsInt | typing.SupportsIndex = 0) -> bool: ...
def LabelText(label: str, txt: str) -> None: ...
def MenuItem(
    label: str,
    shortcut: str | None = None,
    selected: bool = False,
    enabled: bool = True,
) -> bool: ...
def MenuItem2(
    label: str, shortcut: str, p_selected: bool, enabled: bool = True
) -> tuple[bool, bool]: ...
def NewFrame() -> None: ...
def NewLine() -> None: ...
def NextColumn() -> None: ...
@typing.overload
def OpenPopup(
    str_id: str, popup_flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
@typing.overload
def OpenPopup(
    id: typing.SupportsInt | typing.SupportsIndex,
    popup_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def OpenPopupOnItemClick(
    str_id: str | None = None,
    popup_flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def PopButtonRepeat() -> None: ...
def PopClipRect() -> None: ...
def PopFont() -> None: ...
def PopID() -> None: ...
def PopItemWidth() -> None: ...
def PopStyleColor(count: typing.SupportsInt | typing.SupportsIndex = 1) -> None: ...
def PopStyleVar(count: typing.SupportsInt | typing.SupportsIndex = 1) -> None: ...
def PopTabStop() -> None: ...
def PopTextWrapPos() -> None: ...
def ProgressBar(
    fraction: typing.SupportsFloat | typing.SupportsIndex,
    size_arg: Vec2 = ...,
    overlay: str | None = None,
) -> None: ...
def PushButtonRepeat(repeat: bool) -> None: ...
def PushClipRect(
    clip_rect_min: Vec2, clip_rect_max: Vec2, intersect_with_current_clip_rect: bool
) -> None: ...
def PushFont(
    font: Font,
    font_size_base_unscaled: typing.SupportsFloat | typing.SupportsIndex = 0.0,
) -> None: ...
@typing.overload
def PushID(str_id: str) -> None: ...
@typing.overload
def PushID(int_id: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def PushItemWidth(item_width: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
@typing.overload
def PushStyleColor(
    idx: typing.SupportsInt | typing.SupportsIndex,
    col: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
@typing.overload
def PushStyleColor(
    idx: typing.SupportsInt | typing.SupportsIndex, col: Vec4
) -> None: ...
@typing.overload
def PushStyleVar(
    idx: typing.SupportsInt | typing.SupportsIndex,
    val: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
@typing.overload
def PushStyleVar(idx: typing.SupportsInt | typing.SupportsIndex, val: Vec2) -> None: ...
def PushTabStop(tab_stop: bool) -> None: ...
def PushTextWrapPos(
    wrap_local_pos_x: typing.SupportsFloat | typing.SupportsIndex = 0.0,
) -> None: ...
def RadioButton(label: str, active: bool) -> bool: ...
def Render() -> None: ...
def ResetMouseDragDelta(
    button: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SameLine(
    offset_from_start_x: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    spacing: typing.SupportsFloat | typing.SupportsIndex = -1.0,
) -> None: ...
def Selectable(
    label: str,
    selected: bool = False,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    size: Vec2 = ...,
) -> bool: ...
def Selectable2(
    label: str,
    p_selected: bool,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    size: Vec2 = ...,
) -> tuple[bool, bool]: ...
def Separator() -> None: ...
def SeparatorText(label: str) -> None: ...
def SetClipboardText(text: str) -> None: ...
def SetColorEditOptions(flags: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def SetColumnOffset(
    column_index: typing.SupportsInt | typing.SupportsIndex,
    offset_x: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetColumnWidth(
    column_index: typing.SupportsInt | typing.SupportsIndex,
    width: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetCurrentContext(arg0: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def SetCursorPos(local_pos: Vec2) -> None: ...
def SetCursorPosX(local_x: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
def SetCursorPosY(local_y: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
def SetCursorScreenPos(pos: Vec2) -> None: ...
def SetItemDefaultFocus() -> None: ...
def SetItemTooltip(txt: str) -> None: ...
def SetKeyboardFocusHere(
    offset: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetMouseCursor(cursor_type: typing.SupportsInt | typing.SupportsIndex) -> None: ...
def SetNextFrameWantCaptureKeyboard(want_capture_keyboard: bool) -> None: ...
def SetNextFrameWantCaptureMouse(want_capture_mouse: bool) -> None: ...
def SetNextItemAllowOverlap() -> None: ...
def SetNextItemOpen(
    is_open: bool, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
def SetNextItemShortcut(
    key_chord: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetNextItemWidth(
    item_width: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetNextWindowBgAlpha(
    alpha: typing.SupportsFloat | typing.SupportsIndex,
) -> None: ...
def SetNextWindowCollapsed(
    collapsed: bool, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
def SetNextWindowContentSize(size: Vec2) -> None: ...
def SetNextWindowDockID(
    dock_id: typing.SupportsInt | typing.SupportsIndex,
    cond: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def SetNextWindowFocus() -> None: ...
def SetNextWindowPos(
    pos: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0, pivot: Vec2 = ...
) -> None: ...
def SetNextWindowScroll(scroll: Vec2) -> None: ...
def SetNextWindowSize(
    size: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
def SetNextWindowSizeConstraints(size_min: Vec2, size_max: Vec2) -> None: ...
def SetNextWindowViewport(
    viewport_id: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def SetScrollFromPosX(
    local_x: typing.SupportsFloat | typing.SupportsIndex,
    center_x_ratio: typing.SupportsFloat | typing.SupportsIndex = 0.5,
) -> None: ...
def SetScrollFromPosY(
    local_y: typing.SupportsFloat | typing.SupportsIndex,
    center_y_ratio: typing.SupportsFloat | typing.SupportsIndex = 0.5,
) -> None: ...
def SetScrollHereX(
    center_x_ratio: typing.SupportsFloat | typing.SupportsIndex = 0.5,
) -> None: ...
def SetScrollHereY(
    center_y_ratio: typing.SupportsFloat | typing.SupportsIndex = 0.5,
) -> None: ...
def SetScrollX(scroll_x: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
def SetScrollY(scroll_y: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
def SetTabItemClosed(tab_or_docked_window_label: str) -> None: ...
def SetTooltip(txt: str) -> None: ...
@typing.overload
def SetWindowCollapsed(
    collapsed: bool, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def SetWindowCollapsed(
    name: str, collapsed: bool, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def SetWindowFocus() -> None: ...
@typing.overload
def SetWindowFocus(name: str) -> None: ...
def SetWindowFontScale(scale: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
@typing.overload
def SetWindowPos(
    pos: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def SetWindowPos(
    name: str, pos: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def SetWindowSize(
    size: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
@typing.overload
def SetWindowSize(
    name: str, size: Vec2, cond: typing.SupportsInt | typing.SupportsIndex = 0
) -> None: ...
def Shortcut(
    key_chord: typing.SupportsInt | typing.SupportsIndex,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> bool: ...
def ShowDemoWindow() -> bool: ...
def SliderAngle(
    label: str,
    v_rad: typing.SupportsFloat | typing.SupportsIndex,
    v_degrees_min: typing.SupportsFloat | typing.SupportsIndex = -360.0,
    v_degrees_max: typing.SupportsFloat | typing.SupportsIndex = 360.0,
    format: str = "%.0f deg",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float]: ...
def SliderFloat(
    label: str,
    v: typing.SupportsFloat | typing.SupportsIndex,
    v_min: typing.SupportsFloat | typing.SupportsIndex,
    v_max: typing.SupportsFloat | typing.SupportsIndex,
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, float]: ...
def SliderFloatN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex],
    v_min: typing.SupportsFloat | typing.SupportsIndex,
    v_max: typing.SupportsFloat | typing.SupportsIndex,
    format: str = "%.3f",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[float]]: ...
def SliderInt(
    label: str,
    v: typing.SupportsInt | typing.SupportsIndex,
    v_min: typing.SupportsInt | typing.SupportsIndex,
    v_max: typing.SupportsInt | typing.SupportsIndex,
    format: str = "%d",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, int]: ...
def SliderIntN(
    label: str,
    v: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex],
    v_min: typing.SupportsInt | typing.SupportsIndex,
    v_max: typing.SupportsInt | typing.SupportsIndex,
    format: str = "%d",
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
) -> tuple[bool, list[int]]: ...
def SmallButton(label: str) -> bool: ...
def Spacing() -> None: ...
def StyleColorsClassic(dst: Style | None = None) -> None: ...
def StyleColorsDark(dst: Style | None = None) -> None: ...
def StyleColorsLight(dst: Style | None = None) -> None: ...
def TabItemButton(
    label: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
def TableAngledHeadersRow() -> None: ...
def TableGetColumnCount() -> int: ...
def TableGetColumnFlags(
    column_n: typing.SupportsInt | typing.SupportsIndex = -1,
) -> int: ...
def TableGetColumnIndex() -> int: ...
def TableGetColumnName(
    column_n: typing.SupportsInt | typing.SupportsIndex = -1,
) -> str: ...
def TableGetHoveredColumn() -> int: ...
def TableGetRowIndex() -> int: ...
def TableHeader(label: str) -> None: ...
def TableHeadersRow() -> None: ...
def TableNextColumn() -> bool: ...
def TableNextRow(
    row_flags: typing.SupportsInt | typing.SupportsIndex = 0,
    min_row_height: typing.SupportsFloat | typing.SupportsIndex = 0.0,
) -> None: ...
def TableSetBgColor(
    target: typing.SupportsInt | typing.SupportsIndex,
    color: typing.SupportsInt | typing.SupportsIndex,
    column_n: typing.SupportsInt | typing.SupportsIndex = -1,
) -> None: ...
def TableSetColumnEnabled(
    column_n: typing.SupportsInt | typing.SupportsIndex, v: bool
) -> None: ...
def TableSetColumnIndex(
    column_n: typing.SupportsInt | typing.SupportsIndex,
) -> bool: ...
def TableSetupColumn(
    label: str,
    flags: typing.SupportsInt | typing.SupportsIndex = 0,
    init_width_or_weight: typing.SupportsFloat | typing.SupportsIndex = 0.0,
    user_id: typing.SupportsInt | typing.SupportsIndex = 0,
) -> None: ...
def TableSetupScrollFreeze(
    cols: typing.SupportsInt | typing.SupportsIndex,
    rows: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def Text(txt: str) -> None: ...
def TextColored(col: Vec4, txt: str) -> None: ...
def TextDisabled(txt: str) -> None: ...
def TextLink(label: str) -> bool: ...
def TextLinkOpenURL(label: str, url: str | None = None) -> bool: ...
def TextUnformatted(txt: str) -> None: ...
def TextWrapped(txt: str) -> None: ...
@typing.overload
def TreeNode(label: str) -> bool: ...
@typing.overload
def TreeNode(str_id: str, txt: str) -> bool: ...
@typing.overload
def TreeNodeEx(
    label: str, flags: typing.SupportsInt | typing.SupportsIndex = 0
) -> bool: ...
@typing.overload
def TreeNodeEx(
    str_id: str, flags: typing.SupportsInt | typing.SupportsIndex, txt: str
) -> bool: ...
def TreePop() -> None: ...
def TreePush(str_id: str) -> None: ...
def Unindent(indent_w: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None: ...
@typing.overload
def Value(prefix: str, b: bool) -> None: ...
@typing.overload
def Value(prefix: str, v: typing.SupportsInt | typing.SupportsIndex) -> None: ...
@typing.overload
def Value(
    prefix: str,
    v: typing.SupportsFloat | typing.SupportsIndex,
    float_format: str | None = None,
) -> None: ...
