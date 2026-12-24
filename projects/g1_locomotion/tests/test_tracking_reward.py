"""线速度跟踪奖励的 std：0.5 时误差 0.13 m/s 奖励仍有 0.94，后退、侧移系统性偏慢（见 docs/训练结果.md）。"""

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


def test_linear_tracking_std_tightened():
    track_linear = G1VelocityEnvCfg().rewards.track_linear
    assert track_linear.params["std"] == 0.25
    assert track_linear.weight == 1.0
