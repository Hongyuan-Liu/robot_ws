"""与宇树不同的任务设置，对照 docs/任务设计与宇树对照.md 第 2 节；原因见 docs/训练问题记录.md。"""

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


def test_yaw_command_full_range_from_start():
    """第 3 项：转向只练 ±0.1 rad/s 时原地转向学不会；取官方 Isaac Lab G1 平地任务的 ±1.0，不参与课程。"""
    cmd = G1VelocityEnvCfg().commands.base_velocity
    assert cmd.ranges.ang_vel_z == (-1.0, 1.0)
    assert cmd.limit_ranges.ang_vel_z == (-1.0, 1.0)


def test_yaw_reward_weight_matches_official_g1_flat():
    """第 3 项：宇树的权重 0.5 时转向奖励太弱。"""
    assert G1VelocityEnvCfg().rewards.track_yaw.weight == 1.0


def test_standing_envs_raised_for_full_yaw_range():
    """第 5 项：站立环境 2% 时，零命令训练后期变成原地踏步并前漂。"""
    assert G1VelocityEnvCfg().commands.base_velocity.rel_standing_envs == 0.1


def test_linear_tracking_std_tightened():
    """第 7 项：std 0.5 时误差 0.13 m/s 奖励仍有 0.94，后退、侧移系统性偏慢。"""
    track_linear = G1VelocityEnvCfg().rewards.track_linear
    assert track_linear.params["std"] == 0.25
    assert track_linear.weight == 1.0


def test_yaw_tracking_std_kept_at_official_value():
    """第 6 项：track_yaw 的 std 也收紧到 0.25 时原地转向死区扩大到 ±0.5，保持官方的 0.5。"""
    assert G1VelocityEnvCfg().rewards.track_yaw.params["std"] == 0.5
