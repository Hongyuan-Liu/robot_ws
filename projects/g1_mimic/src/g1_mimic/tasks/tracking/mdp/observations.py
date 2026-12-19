"""跟踪任务专用的观测：参考锚点、机器人各刚体相对机器人锚点的位姿。其余观测直接用官方 isaaclab.envs.mdp。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands import MotionCommand


def _rot6d(quat: torch.Tensor) -> torch.Tensor:
    """姿态用旋转矩阵的前两列表示（6 维，连续、无奇异），展平到最后一维。"""
    mat = matrix_from_quat(quat)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """参考锚点在机器人锚点坐标系下的位置，(N, 3)。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, command.anchor_pos_w, command.anchor_quat_w
    )
    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """参考锚点在机器人锚点坐标系下的姿态，(N, 6)。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, command.anchor_pos_w, command.anchor_quat_w
    )
    return _rot6d(ori)


def _robot_body_in_anchor_frame(command: MotionCommand) -> tuple[torch.Tensor, torch.Tensor]:
    num_bodies = len(command.cfg.body_names)
    return subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """机器人各跟踪刚体在其锚点坐标系下的位置，(N, K·3)。"""
    pos_b, _ = _robot_body_in_anchor_frame(env.command_manager.get_term(command_name))
    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """机器人各跟踪刚体在其锚点坐标系下的姿态，(N, K·6)。"""
    _, ori_b = _robot_body_in_anchor_frame(env.command_manager.get_term(command_name))
    return _rot6d(ori_b)
