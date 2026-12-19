"""csv → npz：在 Isaac Lab 3.0 中逐帧回放 csv 动作，记录各刚体的位姿和速度，生成训练用的动作文件。

与 unitree_rl_lab 的 scripts/mimic/csv_to_npz.py 做法相同：只写入根和关节状态、不步进物理，
由仿真器的正运动学（SimulationContext.forward）算出每个刚体的位姿和速度。
输出的关节、刚体按机器人在 Newton 中的顺序排列，四元数为 xyzw，并记下 joint_names、body_names，
加载时据此检查顺序（见 tasks/tracking/mdp/commands.py）。

用法：scripts/csv_to_npz.sh -f <csv> [--input_fps 60] [--output_fps 50] [--output_name <npz>] [--frame_range S E]
"""

import argparse
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="在 Isaac Lab 3.0 中回放 csv 动作，生成训练用的 npz。")
parser.add_argument("--input_file", "-f", type=Path, required=True, help="unitree csv 动作文件")
parser.add_argument("--input_fps", type=int, default=60, help="csv 的帧率")
parser.add_argument("--output_fps", type=int, default=50, help="输出帧率，与策略频率（50 Hz）一致")
parser.add_argument("--output_name", type=Path, help="输出 npz，默认与 csv 同目录同名")
parser.add_argument(
    "--frame_range", nargs=2, type=int, metavar=("START", "END"), help="只取这些帧：从 1 开始计，两端都包含"
)
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from g1_mimic.assets.g1 import G1_MIMIC_CFG, G1_SDK_JOINT_NAMES  # noqa: E402
from g1_mimic.motion.csv_motion import load_csv, resample  # noqa: E402
from g1_mimic.tasks.tracking.physics_cfg import MimicPhysicsCfg  # noqa: E402


@configclass
class ReplaySceneCfg(InteractiveSceneCfg):
    robot = G1_MIMIC_CFG  # 只做正运动学，不需要地面和光照


def replay(sim: sim_utils.SimulationContext, scene: InteractiveScene) -> dict[str, np.ndarray]:
    """逐帧写入状态并做正运动学，返回 npz 的各个数组。"""
    frame_range = tuple(args_cli.frame_range) if args_cli.frame_range else None
    motion = resample(load_csv(args_cli.input_file, args_cli.input_fps, frame_range), args_cli.output_fps)
    device = sim.device
    root_pos, root_quat = motion.root_pos.to(device), motion.root_quat.to(device)
    root_vel = torch.cat([motion.root_lin_vel, motion.root_ang_vel], dim=-1).to(device)
    joint_pos, joint_vel = motion.joint_pos.to(device), motion.joint_vel.to(device)

    robot = scene["robot"]
    joint_ids = robot.find_joints(G1_SDK_JOINT_NAMES, preserve_order=True)[0]  # csv 列 → 机器人关节
    origin = scene.env_origins[0]
    keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    log = {key: [] for key in keys}

    for i in range(root_pos.shape[0]):
        robot.write_root_pose_to_sim_index(root_pose=torch.cat([root_pos[i] + origin, root_quat[i]])[None])
        robot.write_root_velocity_to_sim_index(root_velocity=root_vel[i : i + 1])
        q = robot.data.default_joint_pos.torch.clone()
        qd = robot.data.default_joint_vel.torch.clone()
        q[:, joint_ids], qd[:, joint_ids] = joint_pos[i], joint_vel[i]
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=qd)
        sim.forward()  # 只更新运动学，不步进物理
        scene.update(sim.get_physics_dt())

        data = robot.data
        log["joint_pos"].append(data.joint_pos.torch[0].clone())
        log["joint_vel"].append(data.joint_vel.torch[0].clone())
        log["body_pos_w"].append(data.body_pos_w.torch[0] - origin)
        log["body_quat_w"].append(data.body_quat_w.torch[0].clone())
        log["body_lin_vel_w"].append(data.body_lin_vel_w.torch[0].clone())
        log["body_ang_vel_w"].append(data.body_ang_vel_w.torch[0].clone())

    out = {key: torch.stack(values).cpu().numpy() for key, values in log.items()}
    out["fps"] = np.array([args_cli.output_fps])
    out["joint_names"] = np.array(robot.joint_names)
    out["body_names"] = np.array(robot.body_names)
    return out


def main() -> None:
    output = args_cli.output_name or args_cli.input_file.with_suffix(".npz")
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1.0 / args_cli.output_fps, physics=MimicPhysicsCfg())
    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(ReplaySceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        data = replay(sim, scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **data)
    print(f"[INFO]: 已写出 {output}：{data['joint_pos'].shape[0]} 帧，{args_cli.output_fps} fps")


if __name__ == "__main__":
    main()
