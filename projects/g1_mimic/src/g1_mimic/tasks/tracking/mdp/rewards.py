"""跟踪奖励：误差越小奖励越接近 1，形式均为 exp(-误差 / std²)。

正则项（关节加速度、力矩等）直接用官方 isaaclab.envs.mdp。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_error_magnitude

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionCommand


def _body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    """body_names 在命令的跟踪刚体列表中的位置；None 表示全部。"""
    return [i for i, name in enumerate(command.cfg.body_names) if body_names is None or name in body_names]


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """锚点（躯干）世界位置跟踪。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """锚点世界姿态跟踪。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """各刚体位置跟踪，目标为对齐到机器人锚点后的参考位置（body_pos_relative_w）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = _body_indexes(command, body_names)
    error = torch.sum(torch.square(command.body_pos_relative_w[:, ids] - command.robot_body_pos_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """各刚体姿态跟踪，目标为对齐后的参考姿态（body_quat_relative_w）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = _body_indexes(command, body_names)
    error = quat_error_magnitude(command.body_quat_relative_w[:, ids], command.robot_body_quat_w[:, ids]) ** 2
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """各刚体世界线速度跟踪。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = _body_indexes(command, body_names)
    error = torch.sum(torch.square(command.body_lin_vel_w[:, ids] - command.robot_body_lin_vel_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """各刚体世界角速度跟踪。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = _body_indexes(command, body_names)
    error = torch.sum(torch.square(command.body_ang_vel_w[:, ids] - command.robot_body_ang_vel_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)
