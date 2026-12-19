# CPU 软件渲染开关，由各启动脚本用 source 引入，依赖调用方的 PROJECT_DIR。
#
# 设置 SOFTWARE_GL=1 时，改用 Mesa 的 llvmpipe 在 CPU 上提供 OpenGL，供 --viz newton_gl 和 --video 使用。
# 本机显卡驱动没有装 NVIDIA 的 OpenGL/EGL 库，只能这样渲染；物理仿真和训练仍在 GPU 上运行。
# CPU 渲染较慢，适合训练后录演示，不建议训练时定期录像。

if [[ "${SOFTWARE_GL:-0}" == "1" ]]; then
    # 不连接桌面显示，改用 EGL 离屏渲染，并让 Mesa 使用 llvmpipe。
    unset DISPLAY WAYLAND_DISPLAY
    export LIBGL_ALWAYS_SOFTWARE=1
    export GALLIUM_DRIVER=llvmpipe

    # pyglet 默认使用第 0 个 EGL 设备，即显卡，当前用户无权访问。
    # EGL 设备列表中软件设备排在各块显卡之后，所以取最后一个编号（本机为 3）。已设置时保留。
    if [[ -z "${PYGLET_HEADLESS_DEVICE:-}" ]]; then
        PYGLET_HEADLESS_DEVICE="$("${PROJECT_DIR}/.venv/bin/python" - <<'PY'
import ctypes

import pyglet

pyglet.options["headless"] = True
from pyglet.libs.egl import egl, eglext

count = egl.EGLint()
eglext.eglQueryDevicesEXT(0, None, ctypes.byref(count))
if count.value == 0:
    raise SystemExit("没有可用的 EGL 设备，无法使用软件渲染。")
print(count.value - 1)
PY
)"
        export PYGLET_HEADLESS_DEVICE
    fi
fi
