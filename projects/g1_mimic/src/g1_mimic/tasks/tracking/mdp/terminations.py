"""跟踪失败的判定：机器人偏离参考动作太远时结束回合。超时直接用官方 isaaclab.envs.mdp.time_out。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse

from .rewards import _body_indexes

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionCommand


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """锚点高度与参考相差超过 threshold（m）。只看高度：水平位置本来就允许偏离。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold


def bad_anchor_ori(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """锚点倾斜与参考相差太大：比较重力方向在两个锚点坐标系中的 z 分量。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    gravity = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    motion_z = quat_apply_inverse(command.anchor_quat_w, gravity)[:, 2]
    robot_z = quat_apply_inverse(command.robot_anchor_quat_w, gravity)[:, 2]
    return (motion_z - robot_z).abs() > threshold


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """任一指定刚体（如手、脚）的高度与对齐后的参考相差超过 threshold（m）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = _body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, ids, -1] - command.robot_body_pos_w[:, ids, -1])
    return torch.any(error > threshold, dim=-1)
