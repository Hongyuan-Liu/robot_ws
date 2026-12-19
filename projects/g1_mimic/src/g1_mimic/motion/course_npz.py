"""课程 npz → unitree csv。课程只提供了转换好的 dance1_subject2.npz，没有 csv，用它还原出 csv。

课程 npz 由 Isaac Lab 2.x（PhysX）生成：关节和刚体按运动学树的广度优先顺序排列，四元数为 wxyz。
csv 只需要根位姿和关节角，刚体位姿和速度之后在 Isaac Lab 3.0 中重新计算（见 replay.py）。

用法：python -m g1_mimic.motion.course_npz <课程npz> <输出csv>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from g1_mimic.assets.g1 import G1_SDK_JOINT_NAMES

# PhysX 的关节顺序：G1 运动学树按广度优先展开（同一层内按模型中的子节点顺序）。
# 第 i 个关节驱动第 i+1 个刚体（第 0 个刚体是 pelvis）。正确性由 tests/test_replay_gpu.py 的正运动学比对确认。
PHYSX_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]


# PhysX 的刚体顺序：pelvis，然后依次是 PHYSX_JOINT_NAMES 中各关节的子刚体。
PHYSX_BODY_NAMES = ["pelvis"] + [
    "torso_link" if name == "waist_pitch_joint" else name.replace("_joint", "_link") for name in PHYSX_JOINT_NAMES
]


def course_npz_to_csv(npz_path: Path, csv_path: Path) -> int:
    """把课程 npz 写成 unitree csv，返回帧数。"""
    data = np.load(npz_path, allow_pickle=False)
    root_pos = data["body_pos_w"][:, 0]
    root_quat = data["body_quat_w"][:, 0][:, [1, 2, 3, 0]]  # wxyz → xyzw
    order = [PHYSX_JOINT_NAMES.index(name) for name in G1_SDK_JOINT_NAMES]
    joint_pos = data["joint_pos"][:, order]
    np.savetxt(csv_path, np.concatenate([root_pos, root_quat, joint_pos], axis=1), delimiter=",", fmt="%.6f")
    return root_pos.shape[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("npz", type=Path, help="课程提供的 npz")
    parser.add_argument("csv", type=Path, help="输出的 csv")
    args = parser.parse_args()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    frames = course_npz_to_csv(args.npz, args.csv)
    print(f"已写出 {args.csv}：{frames} 帧")


if __name__ == "__main__":
    main()
