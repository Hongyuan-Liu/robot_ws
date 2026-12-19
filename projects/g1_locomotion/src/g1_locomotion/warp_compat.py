"""旧架构显卡（如本机 Pascal sm_61）上的 Warp 兼容设置：关闭三项会生成无法编译的 CUDA 核的功能。

- enable_mathdx_solver / enable_mathdx_gemm：MuJoCo-Warp 的 tile_cholesky 等核走 MathDx，
  MathDx 不支持 sm_61，编译报 ``Failed to compile LTO 'potrf_...'``；关闭后改用 Warp 自带实现。
- enable_backward：Newton 接触转换核的反向版本形参约 6 KB，超过 4 KB 上限（32 KB 上限需要 sm_70
  和 CUDA 12.1 以上），编译报 ``Formal parameter space overflowed``。本工程只做前向仿真。

Warp 在编译核时才读取这些开关；任务注册和配置加载都要先导入本包，所以总是早于编译。
"""

import os

import torch
import warp as wp

PASCAL_MAX_CAPABILITY = (7, 4)  # Isaac Lab 官方 CUDA 13 构建要求 sm_75 及以上


def needs_pascal_compat() -> bool:
    """可见 GPU 中有低于 sm_75 的设备时返回 True；G1_WARP_PASCAL_COMPAT=0/1 可强制关闭/开启。"""
    forced = os.environ.get("G1_WARP_PASCAL_COMPAT")
    if forced is not None:
        return forced != "0"
    if not torch.cuda.is_available():
        return False
    return any(
        torch.cuda.get_device_capability(i) <= PASCAL_MAX_CAPABILITY for i in range(torch.cuda.device_count())
    )


def apply() -> bool:
    """需要时关闭上述三项功能；返回是否做了修改。"""
    if not needs_pascal_compat():
        return False
    wp.config.enable_mathdx_solver = False
    wp.config.enable_mathdx_gemm = False
    wp.config.enable_backward = False
    return True
