from _typeshed import Incomplete

EGLConfig: Incomplete
EGL_NO_CONTEXT: Incomplete
EGL_NO_DISPLAY: Incomplete
EGL_NO_SURFACE: Incomplete
EGL_CUDA_DEVICE_NV: int
PFNEGLQUERYDEVICESEXTPROC: Incomplete
EGL_PLATFORM_DEVICE_EXT: int
PFNEGLGETPLATFORMDISPLAYEXTPROC: Incomplete
eglGetPlatformDisplayEXT: Incomplete
PFNEGLQUERYDEVICEATTRIBEXTPROC: Incomplete

def eglQueryDevicesEXT(max_devices: int = 10): ...
def eglQueryDeviceAttribEXT(device, attribute): ...

# Everything in OpenGL.EGL is re-exported as well.
def __getattr__(name: str) -> Incomplete: ...
