"""unitree csv 动作文件的读取与重采样。

csv 每行一帧：根位置 (3)、根四元数 (4, xyzw)、29 个关节角（宇树 SDK 顺序），共 36 列。
重采样与 unitree_rl_lab 的 csv_to_npz 相同：位置和关节线性插值、四元数球面插值，
速度用中心差分（torch.gradient），角速度用相邻两帧的相对旋转求得。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp


@dataclass
class CsvMotion:
    root_pos: torch.Tensor  # (N, 3)
    root_quat: torch.Tensor  # (N, 4), xyzw
    joint_pos: torch.Tensor  # (N, 29)，宇树 SDK 顺序
    fps: int


@dataclass
class ResampledMotion(CsvMotion):
    root_lin_vel: torch.Tensor  # (N, 3)，世界系
    root_ang_vel: torch.Tensor  # (N, 3)，世界系
    joint_vel: torch.Tensor  # (N, 29)


def load_csv(path: Path, fps: int, frame_range: tuple[int, int] | None = None) -> CsvMotion:
    """读取 csv。frame_range 为 (起始帧, 结束帧)，从 1 开始计、两端都包含；None 表示全部。"""
    if frame_range is None:
        rows = np.loadtxt(path, delimiter=",", ndmin=2)
    else:
        start, end = frame_range
        rows = np.loadtxt(path, delimiter=",", ndmin=2, skiprows=start - 1, max_rows=end - start + 1)
    data = torch.from_numpy(rows).to(torch.float32)
    return CsvMotion(root_pos=data[:, :3], root_quat=data[:, 3:7], joint_pos=data[:, 7:], fps=fps)


def resample(motion: CsvMotion, output_fps: int) -> ResampledMotion:
    """重采样到 output_fps，并求出根和关节的速度。"""
    num_frames = motion.root_pos.shape[0]
    duration = (num_frames - 1) / motion.fps
    times = torch.arange(0, duration, 1.0 / output_fps, dtype=torch.float32)
    phase = times / duration * (num_frames - 1)
    index_0 = phase.floor().long()
    index_1 = torch.clamp(index_0 + 1, max=num_frames - 1)
    blend = phase - index_0

    def lerp(x: torch.Tensor) -> torch.Tensor:
        return x[index_0] * (1 - blend[:, None]) + x[index_1] * blend[:, None]

    # 官方 quat_slerp 不支持批量，逐帧调用。
    root_quat = torch.stack(
        [
            quat_slerp(motion.root_quat[i], motion.root_quat[j], float(b))
            for i, j, b in zip(index_0, index_1, blend, strict=True)
        ]
    )
    root_pos, joint_pos = lerp(motion.root_pos), lerp(motion.joint_pos)

    dt = 1.0 / output_fps
    # 角速度：q_next ⊗ q_prev⁻¹ 是 2·dt 内的转动，转成轴角后除以 2·dt；首尾两帧复制相邻值。
    rel = quat_mul(root_quat[2:], quat_conjugate(root_quat[:-2]))
    omega = axis_angle_from_quat(rel) / (2.0 * dt)
    root_ang_vel = torch.cat([omega[:1], omega, omega[-1:]])

    return ResampledMotion(
        root_pos=root_pos,
        root_quat=root_quat,
        joint_pos=joint_pos,
        fps=output_fps,
        root_lin_vel=torch.gradient(root_pos, spacing=dt, dim=0)[0],
        root_ang_vel=root_ang_vel,
        joint_vel=torch.gradient(joint_pos, spacing=dt, dim=0)[0],
    )
