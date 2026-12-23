import collections.abc
import typing

import mujoco._enums
import mujoco._render
import mujoco._structs
import numpy
import numpy.typing

__all__: list[str] = [
    "AmbientOcclusionOpts",
    "AmbientOcclusionType",
    "AntialiasingOpts",
    "BloomOpts",
    "Camera",
    "ColorGradingOpts",
    "ColorSpace",
    "Context",
    "ContextConfig",
    "DepthOfFieldOpts",
    "DitheringOpts",
    "DitheringType",
    "DrawMode",
    "FogOpts",
    "FrameStats",
    "GraphicsApi",
    "HazeOpts",
    "HeadlightOpts",
    "IndexType",
    "Light",
    "LightParams",
    "LightType",
    "Material",
    "MaterialOpts",
    "Mesh",
    "MeshConfig",
    "MeshData",
    "MeshPrimitiveType",
    "ModelDecorations",
    "ModelLights",
    "ModelRenderables",
    "ModelResources",
    "PixelFormat",
    "Quality",
    "ReadRequest",
    "Rect",
    "ReflectionOpts",
    "RenderOpts",
    "RenderRequest",
    "RenderTarget",
    "RenderTargetConfig",
    "Renderable",
    "RenderableParams",
    "SamplerType",
    "Scene",
    "SceneParams",
    "ShadowOpts",
    "ShadowType",
    "SkyboxOpts",
    "Texture",
    "TextureConfig",
    "TextureData",
    "ToneMapper",
    "VertexAttribute",
    "VertexAttributeType",
    "VertexAttributeUsage",
    "VignetteOpts",
    "model_render_opts",
]

class LightType:
    """
    Members:

      LIGHT_SPOT

      LIGHT_DIRECTIONAL

      LIGHT_POINT

      LIGHT_IMAGE
    """

    LIGHT_DIRECTIONAL: typing.ClassVar[LightType]
    LIGHT_IMAGE: typing.ClassVar[LightType]
    LIGHT_POINT: typing.ClassVar[LightType]
    LIGHT_SPOT: typing.ClassVar[LightType]
    __members__: typing.ClassVar[dict[str, LightType]]
    @typing.overload
    def __eq__(self, other: LightType) -> bool: ...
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
    def __ne__(self, other: LightType) -> bool: ...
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

class SamplerType:
    """
    Members:

      TEXTURE_2D

      TEXTURE_CUBE

      TEXTURE_SKYBOX
    """

    TEXTURE_2D: typing.ClassVar[SamplerType]
    TEXTURE_CUBE: typing.ClassVar[SamplerType]
    TEXTURE_SKYBOX: typing.ClassVar[SamplerType]
    __members__: typing.ClassVar[dict[str, SamplerType]]
    @typing.overload
    def __eq__(self, other: SamplerType) -> bool: ...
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
    def __ne__(self, other: SamplerType) -> bool: ...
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

class ColorSpace:
    """
    Members:

      COLORSPACE_AUTO

      COLORSPACE_LINEAR

      COLORSPACE_SRGB
    """

    COLORSPACE_AUTO: typing.ClassVar[ColorSpace]
    COLORSPACE_LINEAR: typing.ClassVar[ColorSpace]
    COLORSPACE_SRGB: typing.ClassVar[ColorSpace]
    __members__: typing.ClassVar[dict[str, ColorSpace]]
    @typing.overload
    def __eq__(self, other: ColorSpace) -> bool: ...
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
    def __ne__(self, other: ColorSpace) -> bool: ...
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

class PixelFormat:
    """
    Members:

      PIXEL_FORMAT_UNKNOWN

      PIXEL_FORMAT_R8

      PIXEL_FORMAT_RGB8

      PIXEL_FORMAT_RGBA8

      PIXEL_FORMAT_R32F

      PIXEL_FORMAT_DEPTH32F

      PIXEL_FORMAT_KTX
    """

    PIXEL_FORMAT_DEPTH32F: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_KTX: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_R32F: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_R8: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_RGB8: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_RGBA8: typing.ClassVar[PixelFormat]
    PIXEL_FORMAT_UNKNOWN: typing.ClassVar[PixelFormat]
    __members__: typing.ClassVar[dict[str, PixelFormat]]
    @typing.overload
    def __eq__(self, other: PixelFormat) -> bool: ...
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
    def __ne__(self, other: PixelFormat) -> bool: ...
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

class VertexAttributeUsage:
    """
    Members:

      VERTEX_ATTRIBUTE_USAGE_POSITION

      VERTEX_ATTRIBUTE_USAGE_NORMAL

      VERTEX_ATTRIBUTE_USAGE_TANGENTS

      VERTEX_ATTRIBUTE_USAGE_UV

      VERTEX_ATTRIBUTE_USAGE_COLOR
    """

    VERTEX_ATTRIBUTE_USAGE_COLOR: typing.ClassVar[VertexAttributeUsage]
    VERTEX_ATTRIBUTE_USAGE_NORMAL: typing.ClassVar[VertexAttributeUsage]
    VERTEX_ATTRIBUTE_USAGE_POSITION: typing.ClassVar[VertexAttributeUsage]
    VERTEX_ATTRIBUTE_USAGE_TANGENTS: typing.ClassVar[VertexAttributeUsage]
    VERTEX_ATTRIBUTE_USAGE_UV: typing.ClassVar[VertexAttributeUsage]
    __members__: typing.ClassVar[dict[str, VertexAttributeUsage]]
    @typing.overload
    def __eq__(self, other: VertexAttributeUsage) -> bool: ...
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
    def __ne__(self, other: VertexAttributeUsage) -> bool: ...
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

class VertexAttributeType:
    """
    Members:

      VERTEX_ATTRIBUTE_TYPE_FLOAT2

      VERTEX_ATTRIBUTE_TYPE_FLOAT3

      VERTEX_ATTRIBUTE_TYPE_FLOAT4

      VERTEX_ATTRIBUTE_TYPE_UBYTE4
    """

    VERTEX_ATTRIBUTE_TYPE_FLOAT2: typing.ClassVar[VertexAttributeType]
    VERTEX_ATTRIBUTE_TYPE_FLOAT3: typing.ClassVar[VertexAttributeType]
    VERTEX_ATTRIBUTE_TYPE_FLOAT4: typing.ClassVar[VertexAttributeType]
    VERTEX_ATTRIBUTE_TYPE_UBYTE4: typing.ClassVar[VertexAttributeType]
    __members__: typing.ClassVar[dict[str, VertexAttributeType]]
    @typing.overload
    def __eq__(self, other: VertexAttributeType) -> bool: ...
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
    def __ne__(self, other: VertexAttributeType) -> bool: ...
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

class IndexType:
    """
    Members:

      INDEX_TYPE_U16

      INDEX_TYPE_U32
    """

    INDEX_TYPE_U16: typing.ClassVar[IndexType]
    INDEX_TYPE_U32: typing.ClassVar[IndexType]
    __members__: typing.ClassVar[dict[str, IndexType]]
    @typing.overload
    def __eq__(self, other: IndexType) -> bool: ...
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
    def __ne__(self, other: IndexType) -> bool: ...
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

class MeshPrimitiveType:
    """
    Members:

      MESH_PRIMITIVE_TYPE_TRIANGLES

      MESH_PRIMITIVE_TYPE_LINES
    """

    MESH_PRIMITIVE_TYPE_LINES: typing.ClassVar[MeshPrimitiveType]
    MESH_PRIMITIVE_TYPE_TRIANGLES: typing.ClassVar[MeshPrimitiveType]
    __members__: typing.ClassVar[dict[str, MeshPrimitiveType]]
    @typing.overload
    def __eq__(self, other: MeshPrimitiveType) -> bool: ...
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
    def __ne__(self, other: MeshPrimitiveType) -> bool: ...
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

class GraphicsApi:
    """
    Members:

      GRAPHICS_API_DEFAULT

      GRAPHICS_API_OPENGL

      GRAPHICS_API_VULKAN
    """

    GRAPHICS_API_DEFAULT: typing.ClassVar[GraphicsApi]
    GRAPHICS_API_OPENGL: typing.ClassVar[GraphicsApi]
    GRAPHICS_API_VULKAN: typing.ClassVar[GraphicsApi]
    __members__: typing.ClassVar[dict[str, GraphicsApi]]
    @typing.overload
    def __eq__(self, other: GraphicsApi) -> bool: ...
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
    def __ne__(self, other: GraphicsApi) -> bool: ...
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

class DrawMode:
    """
    Members:

      DRAW_MODE_DEFAULT

      DRAW_MODE_DEFAULT_NO_TEXTURES

      DRAW_MODE_WIREFRAME

      DRAW_MODE_DEPTH

      DRAW_MODE_ISLANDS

      DRAW_MODE_SEGMENTATION_BY_ID

      DRAW_MODE_SEGMENTATION_BY_COLOR
    """

    DRAW_MODE_DEFAULT: typing.ClassVar[DrawMode]
    DRAW_MODE_DEFAULT_NO_TEXTURES: typing.ClassVar[DrawMode]
    DRAW_MODE_DEPTH: typing.ClassVar[DrawMode]
    DRAW_MODE_ISLANDS: typing.ClassVar[DrawMode]
    DRAW_MODE_SEGMENTATION_BY_COLOR: typing.ClassVar[DrawMode]
    DRAW_MODE_SEGMENTATION_BY_ID: typing.ClassVar[DrawMode]
    DRAW_MODE_WIREFRAME: typing.ClassVar[DrawMode]
    __members__: typing.ClassVar[dict[str, DrawMode]]
    @typing.overload
    def __eq__(self, other: DrawMode) -> bool: ...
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
    def __ne__(self, other: DrawMode) -> bool: ...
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

class Quality:
    """
    Members:

      QUALITY_LOW

      QUALITY_MEDIUM

      QUALITY_HIGH

      QUALITY_ULTRA
    """

    QUALITY_HIGH: typing.ClassVar[Quality]
    QUALITY_LOW: typing.ClassVar[Quality]
    QUALITY_MEDIUM: typing.ClassVar[Quality]
    QUALITY_ULTRA: typing.ClassVar[Quality]
    __members__: typing.ClassVar[dict[str, Quality]]
    @typing.overload
    def __eq__(self, other: Quality) -> bool: ...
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
    def __ne__(self, other: Quality) -> bool: ...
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

class ToneMapper:
    """
    Members:

      TONE_MAPPER_LINEAR

      TONE_MAPPER_PBR_NEUTRAL

      TONE_MAPPER_ACES

      TONE_MAPPER_ACES_LEGACY

      TONE_MAPPER_FILMIC
    """

    TONE_MAPPER_ACES: typing.ClassVar[ToneMapper]
    TONE_MAPPER_ACES_LEGACY: typing.ClassVar[ToneMapper]
    TONE_MAPPER_FILMIC: typing.ClassVar[ToneMapper]
    TONE_MAPPER_LINEAR: typing.ClassVar[ToneMapper]
    TONE_MAPPER_PBR_NEUTRAL: typing.ClassVar[ToneMapper]
    __members__: typing.ClassVar[dict[str, ToneMapper]]
    @typing.overload
    def __eq__(self, other: ToneMapper) -> bool: ...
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
    def __ne__(self, other: ToneMapper) -> bool: ...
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

class ShadowType:
    """
    Members:

      SHADOW_TYPE_NONE

      SHADOW_TYPE_HARD

      SHADOW_TYPE_SOFT
    """

    SHADOW_TYPE_HARD: typing.ClassVar[ShadowType]
    SHADOW_TYPE_NONE: typing.ClassVar[ShadowType]
    SHADOW_TYPE_SOFT: typing.ClassVar[ShadowType]
    __members__: typing.ClassVar[dict[str, ShadowType]]
    @typing.overload
    def __eq__(self, other: ShadowType) -> bool: ...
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
    def __ne__(self, other: ShadowType) -> bool: ...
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

class AmbientOcclusionType:
    """
    Members:

      AMBIENT_OCCLUSION_TYPE_NONE

      AMBIENT_OCCLUSION_TYPE_SCALABLE

      AMBIENT_OCCLUSION_TYPE_GROUND_TRUTH
    """

    AMBIENT_OCCLUSION_TYPE_GROUND_TRUTH: typing.ClassVar[AmbientOcclusionType]
    AMBIENT_OCCLUSION_TYPE_NONE: typing.ClassVar[AmbientOcclusionType]
    AMBIENT_OCCLUSION_TYPE_SCALABLE: typing.ClassVar[AmbientOcclusionType]
    __members__: typing.ClassVar[dict[str, AmbientOcclusionType]]
    @typing.overload
    def __eq__(self, other: AmbientOcclusionType) -> bool: ...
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
    def __ne__(self, other: AmbientOcclusionType) -> bool: ...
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

class DitheringType:
    """
    Members:

      DITHERING_TYPE_NONE

      DITHERING_TYPE_TEMPORAL
    """

    DITHERING_TYPE_NONE: typing.ClassVar[DitheringType]
    DITHERING_TYPE_TEMPORAL: typing.ClassVar[DitheringType]
    __members__: typing.ClassVar[dict[str, DitheringType]]
    @typing.overload
    def __eq__(self, other: DitheringType) -> bool: ...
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
    def __ne__(self, other: DitheringType) -> bool: ...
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

class Camera:
    @property
    def orthographic(self) -> bool: ...
    @orthographic.setter
    def orthographic(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        pos: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        forward: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        up: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        frustum_center: typing.SupportsFloat | typing.SupportsIndex | None = None,
        frustum_width: typing.SupportsFloat | typing.SupportsIndex | None = None,
        frustum_bottom: typing.SupportsFloat | typing.SupportsIndex | None = None,
        frustum_top: typing.SupportsFloat | typing.SupportsIndex | None = None,
        frustum_near: typing.SupportsFloat | typing.SupportsIndex | None = None,
        frustum_far: typing.SupportsFloat | typing.SupportsIndex | None = None,
        orthographic: bool | int | None = None,
        projection: typing.SupportsInt | typing.SupportsIndex | None = None,
        distortion: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[8, 1]"]
        | None = None,
    ) -> None: ...
    @property
    def distortion(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[8, 1]", "flags.writeable"
    ]: ...
    @distortion.setter
    def distortion(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[8, 1]"]
    ) -> None: ...
    @property
    def forward(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @forward.setter
    def forward(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def frustum_bottom(self) -> float: ...
    @frustum_bottom.setter
    def frustum_bottom(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def frustum_center(self) -> float: ...
    @frustum_center.setter
    def frustum_center(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def frustum_far(self) -> float: ...
    @frustum_far.setter
    def frustum_far(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def frustum_near(self) -> float: ...
    @frustum_near.setter
    def frustum_near(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def frustum_top(self) -> float: ...
    @frustum_top.setter
    def frustum_top(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def frustum_width(self) -> float: ...
    @frustum_width.setter
    def frustum_width(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def pos(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @pos.setter
    def pos(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def projection(self) -> int: ...
    @projection.setter
    def projection(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def up(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @up.setter
    def up(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...

class Rect:
    def __init__(
        self,
        left: typing.SupportsInt | typing.SupportsIndex | None = None,
        bottom: typing.SupportsInt | typing.SupportsIndex | None = None,
        width: typing.SupportsInt | typing.SupportsIndex | None = None,
        height: typing.SupportsInt | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def bottom(self) -> int: ...
    @bottom.setter
    def bottom(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def height(self) -> int: ...
    @height.setter
    def height(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def left(self) -> int: ...
    @left.setter
    def left(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def width(self) -> int: ...
    @width.setter
    def width(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class VertexAttribute:
    type: VertexAttributeType
    usage: VertexAttributeUsage
    def __init__(
        self,
        usage: VertexAttributeUsage | None = None,
        type: VertexAttributeType | None = None,
    ) -> None: ...

class ContextConfig:
    graphics_api: GraphicsApi
    @property
    def software_rendering(self) -> bool: ...
    @software_rendering.setter
    def software_rendering(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        graphics_api: GraphicsApi | None = None,
        software_rendering: bool | int | None = None,
        native_window: typing.SupportsInt | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def native_window(self) -> int: ...
    @native_window.setter
    def native_window(
        self, arg1: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...

class ShadowOpts:
    type: ShadowType
    def __init__(self, type: ShadowType | None = None) -> None: ...

class MaterialOpts:
    @property
    def enable_textures(self) -> bool: ...
    @enable_textures.setter
    def enable_textures(self, arg1: bool | int) -> None: ...
    rgb_color_type: ColorSpace
    def __init__(
        self,
        rgb_color_type: ColorSpace | None = None,
        enable_textures: bool | int | None = None,
    ) -> None: ...

class HeadlightOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        intensity: typing.SupportsFloat | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def intensity(self) -> float: ...
    @intensity.setter
    def intensity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class SkyboxOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(self, enable: bool | int | None = None) -> None: ...

class HazeOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        ratio: typing.SupportsFloat | typing.SupportsIndex | None = None,
        slices: typing.SupportsInt | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @color.setter
    def color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def ratio(self) -> float: ...
    @ratio.setter
    def ratio(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def slices(self) -> int: ...
    @slices.setter
    def slices(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class FogOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        density: typing.SupportsFloat | typing.SupportsIndex | None = None,
        max_opacity: typing.SupportsFloat | typing.SupportsIndex | None = None,
        distance: typing.SupportsFloat | typing.SupportsIndex | None = None,
        cutoff: typing.SupportsFloat | typing.SupportsIndex | None = None,
        height: typing.SupportsFloat | typing.SupportsIndex | None = None,
        height_falloff: typing.SupportsFloat | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @color.setter
    def color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def cutoff(self) -> float: ...
    @cutoff.setter
    def cutoff(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def density(self) -> float: ...
    @density.setter
    def density(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def distance(self) -> float: ...
    @distance.setter
    def distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def height(self) -> float: ...
    @height.setter
    def height(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def height_falloff(self) -> float: ...
    @height_falloff.setter
    def height_falloff(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def max_opacity(self) -> float: ...
    @max_opacity.setter
    def max_opacity(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...

class BloomOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    @property
    def lens_flare(self) -> bool: ...
    @lens_flare.setter
    def lens_flare(self, arg1: bool | int) -> None: ...
    quality: Quality
    @property
    def starburst(self) -> bool: ...
    @starburst.setter
    def starburst(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        quality: Quality | None = None,
        strength: typing.SupportsFloat | typing.SupportsIndex | None = None,
        levels: typing.SupportsInt | typing.SupportsIndex | None = None,
        lens_flare: bool | int | None = None,
        starburst: bool | int | None = None,
    ) -> None: ...
    @property
    def levels(self) -> int: ...
    @levels.setter
    def levels(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def strength(self) -> float: ...
    @strength.setter
    def strength(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class VignetteOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        mid_point: typing.SupportsFloat | typing.SupportsIndex | None = None,
        roundness: typing.SupportsFloat | typing.SupportsIndex | None = None,
        feather: typing.SupportsFloat | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @color.setter
    def color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def feather(self) -> float: ...
    @feather.setter
    def feather(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def mid_point(self) -> float: ...
    @mid_point.setter
    def mid_point(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def roundness(self) -> float: ...
    @roundness.setter
    def roundness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class ReflectionOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(self, enable: bool | int | None = None) -> None: ...

class DepthOfFieldOpts:
    @property
    def enable(self) -> bool: ...
    @enable.setter
    def enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        enable: bool | int | None = None,
        blur_strength: typing.SupportsFloat | typing.SupportsIndex | None = None,
        focus_distance: typing.SupportsFloat | typing.SupportsIndex | None = None,
        aspect_ratio: typing.SupportsFloat | typing.SupportsIndex | None = None,
        max_aperture_diameter: typing.SupportsFloat
        | typing.SupportsIndex
        | None = None,
    ) -> None: ...
    @property
    def aspect_ratio(self) -> float: ...
    @aspect_ratio.setter
    def aspect_ratio(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def blur_strength(self) -> float: ...
    @blur_strength.setter
    def blur_strength(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def focus_distance(self) -> float: ...
    @focus_distance.setter
    def focus_distance(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def max_aperture_diameter(self) -> float: ...
    @max_aperture_diameter.setter
    def max_aperture_diameter(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...

class DitheringOpts:
    type: DitheringType
    def __init__(self, type: DitheringType | None = None) -> None: ...

class ColorGradingOpts:
    output_color_space: ColorSpace
    tone_mapper: ToneMapper
    def __init__(
        self,
        tone_mapper: ToneMapper | None = None,
        output_color_space: ColorSpace | None = None,
        exposure: typing.SupportsFloat | typing.SupportsIndex | None = None,
        night_adaptation: typing.SupportsFloat | typing.SupportsIndex | None = None,
        contrast: typing.SupportsFloat | typing.SupportsIndex | None = None,
        vibrance: typing.SupportsFloat | typing.SupportsIndex | None = None,
        saturation: typing.SupportsFloat | typing.SupportsIndex | None = None,
        temperature: typing.SupportsFloat | typing.SupportsIndex | None = None,
        tint: typing.SupportsFloat | typing.SupportsIndex | None = None,
        out_red: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        out_green: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        out_blue: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        shadows: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        midtones: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        highlights: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        tonal_ranges: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        slope: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        offset: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        power: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        shadow_gamma: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        mid_point: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        highlight_scale: typing.Annotated[
            numpy.typing.ArrayLike, numpy.float32, "[3, 1]"
        ]
        | None = None,
    ) -> None: ...
    @property
    def contrast(self) -> float: ...
    @contrast.setter
    def contrast(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def exposure(self) -> float: ...
    @exposure.setter
    def exposure(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def highlight_scale(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @highlight_scale.setter
    def highlight_scale(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def highlights(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @highlights.setter
    def highlights(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def mid_point(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @mid_point.setter
    def mid_point(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def midtones(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @midtones.setter
    def midtones(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def night_adaptation(self) -> float: ...
    @night_adaptation.setter
    def night_adaptation(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def offset(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @offset.setter
    def offset(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def out_blue(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @out_blue.setter
    def out_blue(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def out_green(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @out_green.setter
    def out_green(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def out_red(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @out_red.setter
    def out_red(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def power(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @power.setter
    def power(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def saturation(self) -> float: ...
    @saturation.setter
    def saturation(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def shadow_gamma(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @shadow_gamma.setter
    def shadow_gamma(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def shadows(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @shadows.setter
    def shadows(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def slope(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @slope.setter
    def slope(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def temperature(self) -> float: ...
    @temperature.setter
    def temperature(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def tint(self) -> float: ...
    @tint.setter
    def tint(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def tonal_ranges(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @tonal_ranges.setter
    def tonal_ranges(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def vibrance(self) -> float: ...
    @vibrance.setter
    def vibrance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class AntialiasingOpts:
    @property
    def fxaa_enable(self) -> bool: ...
    @fxaa_enable.setter
    def fxaa_enable(self, arg1: bool | int) -> None: ...
    @property
    def tsaa_enable(self) -> bool: ...
    @tsaa_enable.setter
    def tsaa_enable(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        fxaa_enable: bool | int | None = None,
        tsaa_enable: bool | int | None = None,
        msaa_samples: typing.SupportsInt | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def msaa_samples(self) -> int: ...
    @msaa_samples.setter
    def msaa_samples(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class AmbientOcclusionOpts:
    @property
    def bent_normals(self) -> bool: ...
    @bent_normals.setter
    def bent_normals(self, arg1: bool | int) -> None: ...
    low_pass_filter: Quality
    quality: Quality
    @property
    def ssct_enable(self) -> bool: ...
    @ssct_enable.setter
    def ssct_enable(self, arg1: bool | int) -> None: ...
    type: AmbientOcclusionType
    upsampling: Quality
    def __init__(
        self,
        type: AmbientOcclusionType | None = None,
        ssct_enable: bool | int | None = None,
        strength: typing.SupportsFloat | typing.SupportsIndex | None = None,
        power: typing.SupportsFloat | typing.SupportsIndex | None = None,
        quality: Quality | None = None,
        low_pass_filter: Quality | None = None,
        upsampling: Quality | None = None,
        radius: typing.SupportsFloat | typing.SupportsIndex | None = None,
        bent_normals: bool | int | None = None,
    ) -> None: ...
    @property
    def power(self) -> float: ...
    @power.setter
    def power(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def radius(self) -> float: ...
    @radius.setter
    def radius(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def strength(self) -> float: ...
    @strength.setter
    def strength(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class RenderOpts:
    ambient_occlusion: AmbientOcclusionOpts
    antialiasing: AntialiasingOpts
    bloom: BloomOpts
    color_grading: ColorGradingOpts
    depth_of_field: DepthOfFieldOpts
    dithering: DitheringOpts
    fog: FogOpts
    haze: HazeOpts
    headlight: HeadlightOpts
    material: MaterialOpts
    @property
    def post_processing(self) -> bool: ...
    @post_processing.setter
    def post_processing(self, arg1: bool | int) -> None: ...
    reflection: ReflectionOpts
    shadow: ShadowOpts
    skybox: SkyboxOpts
    vignette: VignetteOpts
    def __init__(
        self,
        ambient_occlusion: AmbientOcclusionOpts | None = None,
        antialiasing: AntialiasingOpts | None = None,
        bloom: BloomOpts | None = None,
        color_grading: ColorGradingOpts | None = None,
        depth_of_field: DepthOfFieldOpts | None = None,
        dithering: DitheringOpts | None = None,
        fog: FogOpts | None = None,
        haze: HazeOpts | None = None,
        headlight: HeadlightOpts | None = None,
        material: MaterialOpts | None = None,
        reflection: ReflectionOpts | None = None,
        shadow: ShadowOpts | None = None,
        skybox: SkyboxOpts | None = None,
        vignette: VignetteOpts | None = None,
        post_processing: bool | int | None = None,
    ) -> None: ...

class RenderRequest:
    camera: Camera
    draw_mode: DrawMode
    @property
    def haze(self) -> bool: ...
    @haze.setter
    def haze(self, arg1: bool | int) -> None: ...
    @property
    def headlight(self) -> bool: ...
    @headlight.setter
    def headlight(self, arg1: bool | int) -> None: ...
    @property
    def post_processing(self) -> bool: ...
    @post_processing.setter
    def post_processing(self, arg1: bool | int) -> None: ...
    @property
    def reflections(self) -> bool: ...
    @reflections.setter
    def reflections(self, arg1: bool | int) -> None: ...
    scene: typing.Any
    @property
    def shadows(self) -> bool: ...
    @shadows.setter
    def shadows(self, arg1: bool | int) -> None: ...
    @property
    def skybox(self) -> bool: ...
    @skybox.setter
    def skybox(self, arg1: bool | int) -> None: ...
    target: typing.Any
    viewport: Rect
    def __init__(
        self,
        scene: typing.Any = None,
        camera: Camera | None = None,
        viewport: Rect | None = None,
        target: typing.Any = None,
        draw_mode: DrawMode | None = None,
        post_processing: bool | int | None = None,
        reflections: bool | int | None = None,
        shadows: bool | int | None = None,
        skybox: bool | int | None = None,
        haze: bool | int | None = None,
        headlight: bool | int | None = None,
        headlight_color: typing.Annotated[
            numpy.typing.ArrayLike, numpy.float32, "[3, 1]"
        ]
        | None = None,
        headlight_intensity: typing.SupportsFloat | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def headlight_color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @headlight_color.setter
    def headlight_color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def headlight_intensity(self) -> float: ...
    @headlight_intensity.setter
    def headlight_intensity(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...

class ReadRequest:
    target: typing.Any
    def __del__(self) -> None: ...
    def __init__(self, target: typing.Any = None) -> None: ...
    def free(self) -> None: ...
    def set_buffer(self, buffer: collections.abc.Buffer) -> None: ...

class FrameStats:
    def __init__(
        self, frame_rate: typing.SupportsFloat | typing.SupportsIndex | None = None
    ) -> None: ...
    @property
    def frame_rate(self) -> float: ...
    @frame_rate.setter
    def frame_rate(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class TextureConfig:
    color_space: ColorSpace
    format: PixelFormat
    sampler_type: SamplerType
    def __init__(
        self,
        width: typing.SupportsInt | typing.SupportsIndex | None = None,
        height: typing.SupportsInt | typing.SupportsIndex | None = None,
        format: PixelFormat | None = None,
        color_space: ColorSpace | None = None,
        sampler_type: SamplerType | None = None,
    ) -> None: ...
    @property
    def height(self) -> int: ...
    @height.setter
    def height(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def width(self) -> int: ...
    @width.setter
    def width(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class TextureData:
    def __del__(self) -> None: ...
    def __init__(self) -> None: ...
    def free(self) -> None: ...
    def set_image(self, bytes: bytes) -> None: ...

class MeshConfig:
    index_type: IndexType
    @property
    def interleaved(self) -> bool: ...
    @interleaved.setter
    def interleaved(self, arg1: bool | int) -> None: ...
    primitive_type: MeshPrimitiveType
    def __init__(
        self,
        max_vertices: typing.SupportsInt | typing.SupportsIndex | None = None,
        max_indices: typing.SupportsInt | typing.SupportsIndex | None = None,
        attributes: collections.abc.Sequence[VertexAttribute] | None = None,
        interleaved: bool | int | None = None,
        index_type: IndexType | None = None,
        primitive_type: MeshPrimitiveType | None = None,
    ) -> None: ...
    def attributes(
        self, i: typing.SupportsInt | typing.SupportsIndex
    ) -> VertexAttribute: ...
    @property
    def max_indices(self) -> int: ...
    @max_indices.setter
    def max_indices(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def max_vertices(self) -> int: ...
    @max_vertices.setter
    def max_vertices(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class MeshData:
    @property
    def compute_bounds(self) -> bool: ...
    @compute_bounds.setter
    def compute_bounds(self, arg1: bool | int) -> None: ...
    def __del__(self) -> None: ...
    def __init__(
        self,
        compute_bounds: bool | int | None = None,
        bounds_min: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        bounds_max: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
    ) -> None: ...
    def free(self) -> None: ...
    def set_indices(self, config: MeshConfig, indices: bytes) -> None: ...
    def set_vertices(self, config: MeshConfig, vertices: bytes) -> None: ...
    @property
    def bounds_max(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @bounds_max.setter
    def bounds_max(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def bounds_min(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @bounds_min.setter
    def bounds_min(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...

class SceneParams:
    def __init__(self) -> None: ...

class LightParams:
    @property
    def cast_shadow(self) -> bool: ...
    @cast_shadow.setter
    def cast_shadow(self, arg1: bool | int) -> None: ...
    texture: typing.Any
    type: LightType
    def __init__(
        self,
        type: LightType | None = None,
        texture: typing.Any = None,
        color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        intensity: typing.SupportsFloat | typing.SupportsIndex | None = None,
        cast_shadow: bool | int | None = None,
        range: typing.SupportsFloat | typing.SupportsIndex | None = None,
        cutoff: typing.SupportsFloat | typing.SupportsIndex | None = None,
        softness: typing.SupportsFloat | typing.SupportsIndex | None = None,
        shadow_map_size: typing.SupportsInt | typing.SupportsIndex | None = None,
        bulb_radius: typing.SupportsFloat | typing.SupportsIndex | None = None,
        image_diffuse_scale: typing.SupportsFloat | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def bulb_radius(self) -> float: ...
    @bulb_radius.setter
    def bulb_radius(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @color.setter
    def color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def cutoff(self) -> float: ...
    @cutoff.setter
    def cutoff(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def image_diffuse_scale(self) -> float: ...
    @image_diffuse_scale.setter
    def image_diffuse_scale(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def intensity(self) -> float: ...
    @intensity.setter
    def intensity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def range(self) -> float: ...
    @range.setter
    def range(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def shadow_map_size(self) -> int: ...
    @shadow_map_size.setter
    def shadow_map_size(
        self, arg1: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def softness(self) -> float: ...
    @softness.setter
    def softness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...

class Material:
    color_texture: typing.Any
    @property
    def decor(self) -> bool: ...
    @decor.setter
    def decor(self, arg1: bool | int) -> None: ...
    emissive_texture: typing.Any
    metallic_texture: typing.Any
    normal_texture: typing.Any
    occlusion_texture: typing.Any
    opacity_texture: typing.Any
    orm_texture: typing.Any
    roughness_texture: typing.Any
    @property
    def selected(self) -> bool: ...
    @selected.setter
    def selected(self, arg1: bool | int) -> None: ...
    sleep_state: mujoco._enums.mjtSleepState
    def __init__(
        self,
        color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        segmentation_id: typing.SupportsInt | typing.SupportsIndex | None = None,
        island_id: typing.SupportsInt | typing.SupportsIndex | None = None,
        sleep_state: mujoco._enums.mjtSleepState | None = None,
        uv_scale: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        uv_offset: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
        | None = None,
        scissor: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
        | None = None,
        metallic: typing.SupportsFloat | typing.SupportsIndex | None = None,
        roughness: typing.SupportsFloat | typing.SupportsIndex | None = None,
        specular: typing.SupportsFloat | typing.SupportsIndex | None = None,
        glossiness: typing.SupportsFloat | typing.SupportsIndex | None = None,
        emissive: typing.SupportsFloat | typing.SupportsIndex | None = None,
        reflectance: typing.SupportsFloat | typing.SupportsIndex | None = None,
        decor: bool | int | None = None,
        selected: bool | int | None = None,
        color_texture: typing.Any = None,
        opacity_texture: typing.Any = None,
        normal_texture: typing.Any = None,
        metallic_texture: typing.Any = None,
        roughness_texture: typing.Any = None,
        occlusion_texture: typing.Any = None,
        orm_texture: typing.Any = None,
        emissive_texture: typing.Any = None,
    ) -> None: ...
    @property
    def color(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @color.setter
    def color(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def emissive(self) -> float: ...
    @emissive.setter
    def emissive(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def glossiness(self) -> float: ...
    @glossiness.setter
    def glossiness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def island_id(self) -> int: ...
    @island_id.setter
    def island_id(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def metallic(self) -> float: ...
    @metallic.setter
    def metallic(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def reflectance(self) -> float: ...
    @reflectance.setter
    def reflectance(
        self, arg1: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    @property
    def roughness(self) -> float: ...
    @roughness.setter
    def roughness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def scissor(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[4, 1]", "flags.writeable"
    ]: ...
    @scissor.setter
    def scissor(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[4, 1]"]
    ) -> None: ...
    @property
    def segmentation_id(self) -> int: ...
    @segmentation_id.setter
    def segmentation_id(
        self, arg1: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    @property
    def specular(self) -> float: ...
    @specular.setter
    def specular(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    @property
    def uv_offset(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @uv_offset.setter
    def uv_offset(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    @property
    def uv_scale(
        self,
    ) -> typing.Annotated[
        numpy.typing.NDArray[numpy.float32], "[3, 1]", "flags.writeable"
    ]: ...
    @uv_scale.setter
    def uv_scale(
        self, arg1: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...

class RenderableParams:
    @property
    def cast_shadow(self) -> bool: ...
    @cast_shadow.setter
    def cast_shadow(self, arg1: bool | int) -> None: ...
    @property
    def receive_shadow(self) -> bool: ...
    @receive_shadow.setter
    def receive_shadow(self, arg1: bool | int) -> None: ...
    def __init__(
        self,
        cast_shadow: bool | int | None = None,
        receive_shadow: bool | int | None = None,
        blend_order: typing.SupportsInt | typing.SupportsIndex | None = None,
    ) -> None: ...
    @property
    def blend_order(self) -> int: ...
    @blend_order.setter
    def blend_order(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class RenderTargetConfig:
    color_format: PixelFormat
    depth_format: PixelFormat
    def __init__(
        self,
        width: typing.SupportsInt | typing.SupportsIndex | None = None,
        height: typing.SupportsInt | typing.SupportsIndex | None = None,
        color_format: PixelFormat | None = None,
        depth_format: PixelFormat | None = None,
    ) -> None: ...
    @property
    def height(self) -> int: ...
    @height.setter
    def height(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    @property
    def width(self) -> int: ...
    @width.setter
    def width(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None: ...

class Context:
    def __init__(self, config: ContextConfig) -> None: ...
    def create_light(self, config: LightParams) -> Light: ...
    def create_mesh(self, config: MeshConfig) -> Mesh: ...
    def create_render_target(self, config: RenderTargetConfig) -> RenderTarget: ...
    def create_renderable(self, config: RenderableParams) -> Renderable: ...
    def create_scene(self, config: SceneParams) -> Scene: ...
    def create_texture(self, config: TextureConfig) -> Texture: ...
    def flush(self) -> None: ...
    def get_frame_stats(
        self, frame: typing.SupportsInt | typing.SupportsIndex, stats_out: FrameStats
    ) -> None: ...
    def get_renderer_info(self, info: mujoco._render.MjrRendererInfo) -> None: ...
    def render(
        self,
        req: collections.abc.Sequence[RenderRequest],
        read: collections.abc.Sequence[ReadRequest],
    ) -> int: ...
    def set_clear_color(
        self, color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    def wait_for_frame(
        self, frame: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...

class Texture:
    def get_height(self) -> int: ...
    def get_sampler_type(self) -> SamplerType: ...
    def get_width(self) -> int: ...
    def upload(self, data: TextureData) -> None: ...

class Mesh:
    def upload(self, data: MeshData) -> None: ...

class Scene:
    def add_light(self, light: Light) -> None: ...
    def add_renderable(self, renderable: Renderable) -> None: ...
    def configure_from_model(self, model: mujoco._structs.MjModel) -> None: ...
    def remove_light(self, light: Light) -> None: ...
    def remove_renderable(self, renderable: Renderable) -> None: ...
    def set_msaa(self, samples: typing.SupportsInt | typing.SupportsIndex) -> None: ...
    def set_skybox(self, texture: Texture) -> None: ...

class Light:
    def get_type(self) -> int: ...
    def set_active(self, active: bool | int) -> None: ...
    def set_bulb_radius(
        self, radius: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    def set_cast_shadow(self, enabled: bool | int) -> None: ...
    def set_color(
        self, color: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...
    def set_cutoff(
        self, cutoff: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    def set_intensity(
        self, intensity: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...
    def set_pose(
        self,
        position: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"],
        direction: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"],
    ) -> None: ...
    def set_range(self, range: typing.SupportsFloat | typing.SupportsIndex) -> None: ...
    def set_shadow_map_size(
        self, map_size: typing.SupportsInt | typing.SupportsIndex
    ) -> None: ...
    def set_softness(
        self, softness: typing.SupportsFloat | typing.SupportsIndex
    ) -> None: ...

class Renderable:
    def get_material(self) -> Material: ...
    def set_cast_shadow(self, enabled: bool | int) -> None: ...
    def set_geom_mesh(
        self,
        type: mujoco._enums.mjtGeom,
        nstack: typing.SupportsInt | typing.SupportsIndex,
        nslice: typing.SupportsInt | typing.SupportsIndex,
        nquad: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...
    def set_material(self, material: Material) -> None: ...
    def set_mesh(
        self,
        mesh: Mesh,
        elem_offset: typing.SupportsInt | typing.SupportsIndex,
        elem_count: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...
    def set_pose(
        self,
        position: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"],
        rotation: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[9, 1]"],
    ) -> None: ...
    def set_size(
        self, size: typing.Annotated[numpy.typing.ArrayLike, numpy.float32, "[3, 1]"]
    ) -> None: ...

class RenderTarget:
    def resize(
        self,
        width: typing.SupportsInt | typing.SupportsIndex,
        height: typing.SupportsInt | typing.SupportsIndex,
    ) -> None: ...

class ModelResources:
    def __init__(self, ctx: Context, model: mujoco._structs.MjModel) -> None: ...

class ModelRenderables:
    def __init__(self, scene: Scene, model_resources: ModelResources) -> None: ...
    def get_renderable(
        self,
        obj_type: mujoco._enums.mjtObj,
        obj_index: typing.SupportsInt | typing.SupportsIndex,
        sub_index: typing.SupportsInt | typing.SupportsIndex = -1,
    ) -> Renderable | None: ...
    def set_options(self, opt: mujoco._structs.MjvOption) -> None: ...
    def update(self, data: mujoco._structs.MjData) -> None: ...

class ModelLights:
    def __init__(self, scene: Scene, model_resources: ModelResources) -> None: ...
    def get_light(
        self, index: typing.SupportsInt | typing.SupportsIndex
    ) -> Light | None: ...
    def set_options(self, opt: mujoco._structs.MjvOption) -> None: ...
    def update(self, data: mujoco._structs.MjData) -> None: ...

class ModelDecorations:
    def __init__(
        self,
        ctx: Context,
        scene: Scene,
        model: mujoco._structs.MjModel,
        num_geoms: typing.SupportsInt | typing.SupportsIndex = 2000,
    ) -> None: ...
    def update(
        self,
        data: mujoco._structs.MjData,
        vis_option: mujoco._structs.MjvOption,
        perturb: mujoco._structs.MjvPerturb,
        camera: mujoco._structs.MjvCamera,
        viewport: Rect,
        extra_geoms: collections.abc.Sequence[mujoco._structs.MjvGeom],
    ) -> None: ...

def model_render_opts(opts: RenderOpts, model: mujoco._structs.MjModel) -> None: ...
