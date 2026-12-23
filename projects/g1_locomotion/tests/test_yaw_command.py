"""转向：训练命令范围和奖励权重取官方 Isaac Lab G1 平地任务的值（core/velocity/config/g1/flat_env_cfg.py）。

原先转向只练 ±0.1 rad/s、权重 0.5，误差 0.1 时奖励仍有 0.96，原地转向没学会（见 docs/训练结果.md）。
"""

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


def test_yaw_command_range_matches_official_g1_flat():
    cmd = G1VelocityEnvCfg().commands.base_velocity
    assert cmd.ranges.ang_vel_z == (-1.0, 1.0)  # 从第 0 轮起就练完整范围，不参与速度课程
    assert cmd.limit_ranges.ang_vel_z == (-1.0, 1.0)


def test_yaw_reward_matches_official_g1_flat():
    track_yaw = G1VelocityEnvCfg().rewards.track_yaw
    assert track_yaw.weight == 1.0
    assert track_yaw.params["std"] == 0.5


def test_standing_envs_raised_for_full_yaw_range():
    # 转向练满 ±1.0 后，零命令附近几乎都是要踏步转身的样本；2% 的站立环境不够，
    # 训练后期零命令会变成原地踏步并前漂（见 docs/训练结果.md）。
    assert G1VelocityEnvCfg().commands.base_velocity.rel_standing_envs == 0.1
