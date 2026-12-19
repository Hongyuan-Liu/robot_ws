"""事件：启动时随机化摩擦和躯干质量，回合重置时设置初始状态，运行中定时推扰。"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


@configclass
class EventsCfg:
    # ---- startup：环境启动时执行一次
    material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            # Newton 只有一个摩擦系数，取 static_friction_range，每个碰撞形状单独采样；
            # dynamic_friction_range、num_buckets、make_consistent 是 PhysX 参数，Newton 忽略。
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": False,
        },
    )
    torso_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),  # 在原质量上加 -1～3 kg
            "operation": "add",
            "distribution": "uniform",
            "recompute_inertia": True,  # 转动惯量按质量比例缩放
            "min_mass": 1e-6,
        },
    )

    # ---- reset：每个回合开始时执行
    external_wrench = EventTermCfg(  # 范围全为 0，实际不施加；与宇树配置保持一致
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )
    root_state = EventTermCfg(  # 水平位置 ±0.5 m、朝向任意，速度为 0
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    joint_state = EventTermCfg(  # 默认值乘随机系数；默认角速度为 0，所以关节从静止开始
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # ---- interval：每 5 s 在当前水平速度上加 ±0.5 m/s 的随机增量
    push = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )
