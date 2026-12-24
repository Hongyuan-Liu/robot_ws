"""鲁棒性评估的纯计算部分：命令分组、误差拆解、切换响应时间、汇总，以及评估条件。"""

import math

import torch

from g1_locomotion.robust_evaluation import (
    FIXED_COMMANDS,
    SWITCH_COMMANDS,
    apply_robust_conditions,
    group_commands,
    settle_steps,
    split_error,
    summarize,
)
from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg

GROUPS = len(FIXED_COMMANDS) + 1


def test_group_commands_fixed_groups_and_switch_segments():
    like = torch.zeros(1)

    def same(row, command):
        return torch.allclose(row, torch.tensor(command))

    first = group_commands(group_size=2, step=0, period_steps=10, like=like)
    assert first.shape == (GROUPS * 2, 3)
    assert same(first[0], FIXED_COMMANDS[0]) and same(first[1], FIXED_COMMANDS[0])
    assert same(first[2], FIXED_COMMANDS[1])
    assert same(first[-1], SWITCH_COMMANDS[0])
    assert same(group_commands(2, step=10, period_steps=10, like=like)[-1], SWITCH_COMMANDS[1])
    # 超过最后一段后保持最后一个命令
    assert same(group_commands(2, step=10_000, period_steps=10, like=like)[-1], SWITCH_COMMANDS[-1])


def test_split_error_separates_bias_and_sway():
    t = torch.arange(400, dtype=torch.float32)
    sway = 0.1 * torch.sin(2 * math.pi * t / 40)  # 整周期，平均值为 0，RMS = 0.1 / √2
    velocity = torch.stack([0.4 + sway, torch.zeros_like(t), torch.full_like(t, 0.45)], dim=-1)[:, None, :]
    mean, bias, sway_rms = split_error(velocity, (0.5, 0.0, 0.5))
    assert torch.allclose(mean[0], torch.tensor([0.4, 0.0, 0.45]), atol=1e-5)
    assert torch.allclose(bias[0], torch.tensor([-0.1, 0.0, -0.05]), atol=1e-5)
    assert abs(float(sway_rms[0]) - 0.1 / math.sqrt(2)) < 1e-4


def test_settle_steps_first_step_within_tolerance():
    ramp = torch.tensor([0.0, 0.2, 0.4, 0.45, 0.5, 0.5])  # 0.45 起误差 < 0.15（0.4 时误差恰为 0.1 也算）
    velocity = torch.stack([ramp, torch.zeros(6), torch.zeros(6)], dim=-1)
    never = torch.zeros(6, 3)
    steps = settle_steps(torch.stack([velocity, never], dim=1), (0.5, 0.0, 0.0))
    assert steps[0].item() == 2
    assert math.isnan(steps[1].item())


def test_summarize_excludes_fallen_envs_and_reports_fall_fraction():
    steps, group_size = 1000, 2
    velocity = torch.zeros(steps, GROUPS * group_size, 3)
    velocity[:, 0, 0] = 0.5  # 第 0 组（命令 0.5 前进）：env0 跟住
    velocity[:, 1, 0] = 9.0  # env1 倒地，不应计入稳态指标
    fell_at = torch.full((GROUPS * group_size,), -1, dtype=torch.long)
    fell_at[1] = 300
    zeros = torch.zeros(steps, GROUPS * group_size)
    report = summarize(velocity, zeros, zeros, fell_at, group_size, step_dt=0.02)
    first = report["fixed"][0]
    assert first["fall_fraction"] == 0.5
    assert first["survivors"] == 1
    assert first["mean_velocity"][0] == 0.5 and first["bias"][0] == 0.0
    assert len(report["fixed"]) == len(FIXED_COMMANDS)
    assert len(report["switch"]["segments"]) == len(SWITCH_COMMANDS)
    assert report["switch"]["fall_fraction"] == 0.0


def test_robust_conditions_keep_training_disturbances():
    cfg = G1VelocityEnvCfg()
    apply_robust_conditions(cfg)
    assert cfg.curriculum.velocity is None
    assert cfg.commands.base_velocity.rel_standing_envs == 0.0
    assert cfg.events.push is not None and cfg.events.material is not None and cfg.events.torso_mass is not None
    assert cfg.observations.policy.enable_corruption
    assert cfg.events.root_state.params["pose_range"]  # 初始位姿仍随机
