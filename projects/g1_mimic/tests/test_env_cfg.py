"""环境配置的关键取值（与 unitree_rl_lab dance_102 相同）。只解析配置，不建仿真。"""

from pathlib import Path

import gymnasium as gym

TASK_ID = "G1Mimic-Tracking-Dance1-G1"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_task_registered():
    import g1_mimic.tasks  # noqa: F401

    spec = gym.spec(TASK_ID)
    assert spec.kwargs["env_cfg_entry_point"].endswith("env_cfg:G1MimicEnvCfg")


def test_env_cfg_values():
    from g1_mimic.tasks.tracking.env_cfg import G1MimicEnvCfg

    cfg = G1MimicEnvCfg()
    assert cfg.sim.dt == 0.005
    assert cfg.decimation == 4
    assert cfg.episode_length_s == 30.0
    motion = cfg.commands.motion
    assert motion.anchor_body_name == "torso_link"
    assert len(motion.body_names) == 14
    assert Path(motion.motion_file) == PROJECT_DIR / "motions/dance1_subject2.npz"
    assert cfg.rewards.motion_body_pos.weight == 1.0
    assert cfg.rewards.motion_body_pos.params["std"] == 0.3
    assert cfg.terminations.anchor_pos.params["threshold"] == 0.25


def test_agent_cfg_values():
    from g1_mimic.tasks.tracking.agents.rsl_rl_ppo_cfg import G1MimicPPORunnerCfg

    cfg = G1MimicPPORunnerCfg()
    assert cfg.experiment_name == "g1_mimic"
    assert cfg.algorithm.entropy_coef == 0.005
    assert cfg.save_interval == 500


def test_play_mode_points_camera_at_motion(tmp_path):
    """演示从第 0 帧开始；动作不在原点附近（课程舞蹈在 (6, -4.5) 一带），相机要对准动作的水平中心。"""
    import numpy as np

    from g1_mimic.tasks.tracking.env_cfg import G1MimicEnvCfg

    path = tmp_path / "m.npz"
    body_pos = np.zeros((2, 3, 3), np.float32)
    body_pos[:, 0] = [[5.0, -4.0, 0.8], [7.0, -6.0, 0.8]]
    np.savez(path, body_pos_w=body_pos)
    cfg = G1MimicEnvCfg()
    cfg.commands.motion.motion_file = str(path)
    cfg.play_mode()
    assert cfg.scene.num_envs == 1
    assert cfg.events.push_robot is None
    assert cfg.commands.motion.start_from_first_frame  # 从舞蹈开头播放，训练时为 False
    # 相机写在官方的 default_visualizer_cfg 里：--viz 选中的任何查看器（含录像用的 newton_gl）都会用它。
    assert cfg.sim.default_visualizer_cfg.lookat == (6.0, -5.0, 0.8)
    assert cfg.sim.default_visualizer_cfg.eye == (9.0, -8.0, 2.5)
    # visualizer_cfgs 仍是单个 Viser 配置，命令行 env.sim.visualizer_cfgs.port=8081 才能生效。
    assert cfg.sim.visualizer_cfgs.visualizer_type == "viser"


def test_uses_backend_neutral_material_and_no_unused_sensor_options():
    """材质用官方与后端无关的 RigidBodyMaterialBaseCfg（RigidBodyMaterialCfg 已弃用）；不开没人用的 air time。"""
    from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

    from g1_mimic.tasks.tracking.env_cfg import G1MimicEnvCfg

    cfg = G1MimicEnvCfg()
    assert type(cfg.scene.terrain.physics_material) is RigidBodyMaterialBaseCfg
    assert type(cfg.sim.physics_material) is RigidBodyMaterialBaseCfg
    assert not cfg.scene.contact_forces.track_air_time
