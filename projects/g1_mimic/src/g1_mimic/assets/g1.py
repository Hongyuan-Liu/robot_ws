"""G1 29 自由度机器人：USD 模型和 BeyondMimic 的执行器参数（取自 unitree_rl_lab 的 UNITREE_G1_29DOF_MIMIC_CFG）。

与速度任务不同，PD 增益按电机的转子惯量（armature）统一算出：
固有频率 10 Hz、阻尼比 2，stiffness = armature·ω²，damping = 2·ζ·armature·ω。
"""

import math
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

MODEL_PATH = Path(__file__).resolve().parent / "data/g1_29dof/g1_29dof_rev_1_0.usd"

# unitree csv 动作文件的关节列顺序（宇树 SDK 顺序，与 MJCF 深度优先顺序相同）。
G1_SDK_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# 各型号电机的转子惯量，kg·m²
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * math.pi  # 10 Hz
DAMPING_RATIO = 2.0


def _stiffness(armature: float) -> float:
    return armature * NATURAL_FREQ**2


def _damping(armature: float) -> float:
    return 2.0 * DAMPING_RATIO * armature * NATURAL_FREQ


def _motor(joints: dict[str, tuple[float, float, float]]) -> ImplicitActuatorCfg:
    """一组关节：关节正则 → (转子惯量 kg·m², 力矩上限 N·m, 速度上限 rad/s)。"""
    return ImplicitActuatorCfg(
        joint_names_expr=list(joints),
        joint_effort_limit={name: effort for name, (_, effort, _) in joints.items()},
        joint_velocity_limit={name: velocity for name, (_, _, velocity) in joints.items()},
        stiffness={name: _stiffness(armature) for name, (armature, _, _) in joints.items()},
        damping={name: _damping(armature) for name, (armature, _, _) in joints.items()},
        armature={name: armature for name, (armature, _, _) in joints.items()},
    )


G1_MIMIC_CFG = ArticulationCfg(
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
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    soft_joint_pos_limit_factor=0.9,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        rot=(0.0, 0.0, 0.0, 1.0),  # xyzw
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": _motor(
            {
                ".*_hip_pitch_joint": (ARMATURE_7520_14, 88.0, 32.0),
                ".*_hip_roll_joint": (ARMATURE_7520_22, 139.0, 20.0),
                ".*_hip_yaw_joint": (ARMATURE_7520_14, 88.0, 32.0),
                ".*_knee_joint": (ARMATURE_7520_22, 139.0, 20.0),
            }
        ),
        # 踝和腰部俯仰、横滚由两个电机通过连杆驱动，等效转子惯量（从而增益）取单个电机的 2 倍。
        "feet": _motor(
            {
                ".*_ankle_pitch_joint": (2 * ARMATURE_5020, 50.0, 37.0),
                ".*_ankle_roll_joint": (2 * ARMATURE_5020, 50.0, 37.0),
            }
        ),
        "waist": _motor(
            {"waist_roll_joint": (2 * ARMATURE_5020, 50.0, 37.0), "waist_pitch_joint": (2 * ARMATURE_5020, 50.0, 37.0)}
        ),
        "waist_yaw": _motor({"waist_yaw_joint": (ARMATURE_7520_14, 88.0, 32.0)}),
        "arms": _motor(
            {
                ".*_shoulder_pitch_joint": (ARMATURE_5020, 25.0, 37.0),
                ".*_shoulder_roll_joint": (ARMATURE_5020, 25.0, 37.0),
                ".*_shoulder_yaw_joint": (ARMATURE_5020, 25.0, 37.0),
                ".*_elbow_joint": (ARMATURE_5020, 25.0, 37.0),
                ".*_wrist_roll_joint": (ARMATURE_5020, 25.0, 37.0),
                ".*_wrist_pitch_joint": (ARMATURE_4010, 5.0, 22.0),
                ".*_wrist_yaw_joint": (ARMATURE_4010, 5.0, 22.0),
            }
        ),
    },
)

# 动作缩放：策略输出 ±1 对应 ±0.25·力矩上限/刚度 的关节角偏移，与上游相同。
G1_ACTION_SCALE: dict[str, float] = {
    name: 0.25 * actuator.joint_effort_limit[name] / actuator.stiffness[name]
    for actuator in G1_MIMIC_CFG.actuators.values()
    for name in actuator.joint_names_expr
}
