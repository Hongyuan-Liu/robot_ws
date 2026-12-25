"""奖励：19 项，函数和权重与宇树相同，只有两处不同：track_yaw 的权重取官方 Isaac Lab G1 平地任务的 1.0（宇树为 0.5）；
track_linear 和 track_yaw 的 std 为 0.25（宇树和官方为 0.5）。

每步总奖励 = Σ（函数返回值 × weight）× 环境步长 0.02 s；各函数返回非负值，负权重即惩罚。
"""

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.rewards import feet_slide, track_lin_vel_xy_yaw_frame_exp

from g1_locomotion.assets.g1 import FEET_NAMES

from ... import mdp as task_mdp


def feet_sensor():
    """接触传感器中的左右脚。每项奖励各用一个新对象，框架会把解析出的索引写回其中。"""
    return SceneEntityCfg("contact_forces", body_names=FEET_NAMES, preserve_order=True)


def feet_asset():
    """机器人中的左右脚刚体，顺序与 feet_sensor 一致。"""
    return SceneEntityCfg("robot", body_names=FEET_NAMES, preserve_order=True)


@configclass
class RewardsCfg:
    # ---- 速度跟踪：exp(-误差² / std²)
    track_linear = RewardTermCfg(  # 水平线速度，在只随偏航转动的坐标系中比较
        func=track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        # std 0.25（宇树和官方 0.5）：0.5 时误差 0.13 m/s 奖励仍有 0.94，后退、侧移系统性偏慢
        params={"command_name": "base_velocity", "std": 0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    track_yaw = RewardTermCfg(  # 权重 1.0：宇树的 0.5 时转向奖励太弱，原地转向学不会
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        # std 0.25，与 track_linear 一致：只收紧线速度时，原地转 0.4 rad/s 完全不转奖励还有 0.53，死区扩大到 ±0.4
        params={"command_name": "base_velocity", "std": 0.25},
    )
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.15)  # 未失败即为 1，超时不算失败

    # ---- 机体晃动
    vertical_velocity = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0)
    angular_velocity = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)  # 侧倾、俯仰角速度

    # ---- 关节与动作
    joint_velocity = RewardTermCfg(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acceleration = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_change = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05)
    joint_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-5.0)  # 超出软限位的角度
    power = RewardTermCfg(func=task_mdp.joint_power, weight=-2e-5, params={"asset_cfg": SceneEntityCfg("robot")})

    # ---- 姿态：关节相对默认角度的偏差绝对值之和；机体倾斜；根部高度
    arm_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"])},
    )
    waist_posture = RewardTermCfg(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*")},
    )
    hip_posture = RewardTermCfg(  # 只约束侧摆和扭转，不约束前后摆腿的 hip_pitch
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    upright = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-5.0)
    height = RewardTermCfg(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})  # 根部世界高度，m

    # ---- 步态与脚部
    gait = RewardTermCfg(  # 左右脚交替：周期 0.8 s，右脚相位滞后半个周期，每只脚前 55% 相位着地
        func=task_mdp.gait_contact,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": feet_sensor(),
            "period": 0.8,
            "offsets": (0.0, 0.5),
            "stance_ratio": 0.55,
        },
    )
    sliding = RewardTermCfg(  # 着地（接触力 > 1 N）时脚的水平速度
        func=feet_slide,
        weight=-0.2,
        params={"sensor_cfg": feet_sensor(), "asset_cfg": feet_asset()},
    )
    clearance = RewardTermCfg(  # 移动中的脚接近 0.1 m 高度，公式见 mdp/rewards.py
        func=task_mdp.swing_clearance,
        weight=1.0,
        params={"asset_cfg": feet_asset(), "target_height": 0.1, "std": 0.05, "tanh_mult": 2.0},
    )
    non_foot_contacts = RewardTermCfg(  # 接触力超过 1 N 的非踝部刚体数
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*")},
    )
