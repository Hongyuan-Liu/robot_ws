"""G1 29 自由度机器人：USD 模型、初始姿态和 PD 执行器，参数与宇树 unitree_rl_lab 相同。"""

from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

MODEL_PATH = Path(__file__).resolve().parent / "data/g1_29dof/g1_29dof_rev_1_0.usd"

FEET_NAMES = ["left_ankle_roll_link", "right_ankle_roll_link"]  # 步态、滑动、抬脚奖励按此顺序选左右脚

G1_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=UsdFileCfg(
        usd_path=str(MODEL_PATH),
        fix_root_link=False,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,  # PhysX 专用，Newton 忽略
        ),
        articulation_props=[
            # 求解迭代次数是 PhysX 专用参数，Newton 忽略；保留以便与宇树配置对照。
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            # Newton 读取自己的自碰撞开关，显式写出，不依赖回退到上面的 PhysX 设置。
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    soft_joint_pos_limit_factor=0.9,  # 软限位取硬限位范围的中间 90%，供 joint_limits 奖励使用
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),  # 根连杆（骨盆）高度，m
        rot=(0.0, 0.0, 0.0, 1.0),  # xyzw
        joint_pos={  # rad；未列出的关节为 0
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    # 隐式 PD，由物理引擎求解。力矩上限 N·m，速度上限 rad/s，stiffness（Kp）N·m/rad，
    # damping（Kd）N·m·s/rad，armature（转子惯量）kg·m²。按电机型号分 4 组。
    actuators={
        "hip_yaw_pitch": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"],
            joint_effort_limit=88.0,
            joint_velocity_limit=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,
        ),
        "hip_roll_knee": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_joint", ".*_knee_joint"],
            joint_effort_limit=139.0,
            joint_velocity_limit=20.0,
            stiffness={".*_hip_roll_joint": 100.0, ".*_knee_joint": 150.0},
            damping={".*_hip_roll_joint": 2.0, ".*_knee_joint": 4.0},
            armature=0.01,
        ),
        "ankle_upper_body": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_ankle_.*",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            joint_effort_limit=25.0,
            joint_velocity_limit=37.0,
            stiffness=40.0,
            damping={
                ".*_shoulder_.*": 1.0,
                ".*_elbow_joint": 1.0,
                ".*_wrist_roll_joint": 1.0,
                ".*_ankle_.*": 2.0,
                "waist_.*": 5.0,
            },
            armature=0.01,
        ),
        "wrist_pitch_yaw": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_yaw_joint"],
            joint_effort_limit=5.0,
            joint_velocity_limit=22.0,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
