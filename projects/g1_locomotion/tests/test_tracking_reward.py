"""速度跟踪奖励的 std（见 docs/训练问题记录.md 第 6、7 项）。

线速度：0.5 时误差 0.13 m/s 奖励仍有 0.94，后退、侧移系统性偏慢。
转向：线速度收紧而转向仍为 0.5 时，原地转 0.4 rad/s 完全不转奖励还有 0.53，死区扩大到 ±0.4。
"""

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


def test_linear_tracking_std_tightened():
    track_linear = G1VelocityEnvCfg().rewards.track_linear
    assert track_linear.params["std"] == 0.25
    assert track_linear.weight == 1.0


def test_yaw_tracking_std_matches_linear():
    rewards = G1VelocityEnvCfg().rewards
    assert rewards.track_yaw.params["std"] == 0.25
    assert rewards.track_yaw.params["std"] == rewards.track_linear.params["std"]
