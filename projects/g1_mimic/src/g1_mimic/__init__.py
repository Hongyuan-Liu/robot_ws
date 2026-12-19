"""G1 动作跟踪任务（BeyondMimic，Isaac Lab 3.0 + Newton）。"""

from . import warp_compat

# 导入本包时立即应用，保证早于任何物理核的编译。
warp_compat.apply()
