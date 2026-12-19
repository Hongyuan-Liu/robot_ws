"""本任务特有的奖励函数（官方没有的部分），公式与宇树相同。

返回每个环境的原始分数，形状 (N,)；权重和步长由奖励管理器统一乘。脚部数据两列依次为左脚、右脚。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def phase_contact_score(contacts, elapsed, period, offsets, stance_ratio):
    """每只脚的实际接触与期望一致记 1 分，返回 0～2。

    期望：相位 =（elapsed / period + offset）mod 1，相位 < stance_ratio 时应着地。
    contacts 形状 (N, 2)，elapsed 为回合计时 (N,)，单位 s。
    """
    phases = ((elapsed % period / period)[:, None] + elapsed.new_tensor(offsets)) % 1.0
    return ((phases < stance_ratio) == contacts).float().sum(dim=1)


def clearance_score(heights, speeds, target_height, std, tanh_mult):
    """exp(-Σ (h - target)² · tanh(tanh_mult · v) / std)，范围 0～1。

    脚移动越快，高度误差的权重越大；两脚都不动时为 1。注意这里除以 std，不是 std²（宇树原式）。
    heights 为脚部刚体原点的世界高度，speeds 为水平速度，形状都是 (N, 2)。
    """
    weighted_error = (heights - target_height).square() * torch.tanh(tanh_mult * speeds)
    return torch.exp(-weighted_error.sum(dim=1) / std)


def moving_command(env, command_name):
    """目标命令三个分量（vx、vy、wz）的范数大于 0.1 时为 True；宇树原式，不区分单位。"""
    return env.command_manager.get_command(command_name).norm(dim=1) > 0.1


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
    """Σ |力矩 × 角速度|，W。隐式 PD 的 applied_effort 是估算值，不是物理引擎实际施加的力矩。"""
    robot = env.scene[asset_cfg.name]
    torque = robot.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    velocity = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return (torque * velocity).abs().sum(dim=1)


def gait_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    offsets: tuple,
    stance_ratio: float,
):
    """步态分数（见 phase_contact_score）；命令接近 0（原地站立）时为 0。"""
    contacts = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    if contacts.shape[1] != 2:
        raise ValueError("G1 步态奖励必须按左、右顺序选中两只脚")
    score = phase_contact_score(contacts, env.episode_length_buf * env.step_dt, period, offsets, stance_ratio)
    return score * moving_command(env, command_name)


def swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
):
    """抬脚分数（见 clearance_score）。与宇树相同，不按接触状态或命令筛选。"""
    robot = env.scene[asset_cfg.name]
    heights = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    speeds = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    if heights.shape[1] != 2:
        raise ValueError("摆脚奖励需要左右两只脚")
    return clearance_score(heights, speeds, target_height, std, tanh_mult)
