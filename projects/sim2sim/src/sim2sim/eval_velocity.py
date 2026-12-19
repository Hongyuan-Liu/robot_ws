"""速度跟踪任务的 sim2sim 批量评估：在 CPU 版 MuJoCo 4.x 中用固定速度命令运行 LEAPP 导出的策略。

输出指标、CSV 和视频。指标与 Isaac Lab 中的评估（g1_locomotion/scripts/evaluate.sh）相同：
在每个策略步之前采样，取整回合的平均，便于直接对比两个仿真器。
适用于速度命令分量为 lin_vel_x、lin_vel_y、ang_vel_z 的任务；控制流程见 core.py。

用法（在 projects/sim2sim 下）：
    scripts/eval_velocity.sh <导出目录> --command 0.5 0 0
    scripts/eval_velocity.sh <导出目录> --command 1.0 0 0 --output r.json --csv r.csv
    SOFTWARE_GL=1 scripts/eval_velocity.sh <导出目录> --duration 10 --video walk.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from sim2sim.core import Deployment, resolve_inputs, setup_offscreen_gl

VELOCITY_PARTS = ["lin_vel_x", "lin_vel_y", "ang_vel_z"]
CSV_HEADER = ["t_s", "vx_b", "vy_b", "vz_b", "wz_b", "root_height", "tilt_rad"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="LEAPP 导出目录（scripts/export.sh 生成），或其中的 YAML。")
    parser.add_argument("--config", type=Path, default=None, help="部署配置；默认用导出目录里的 deploy_config.yaml。")
    parser.add_argument("--mjcf", type=Path, default=None,
                        help="机器人 MJCF；默认在 robots/ 下找与部署配置中模型名同名的 .xml。")
    parser.add_argument("--command-name", default="base_velocity", help="速度命令在 LEAPP 中的名称。")
    parser.add_argument("--command", type=float, nargs=3, default=[0.5, 0.0, 0.0], metavar=("VX", "VY", "WZ"),
                        help="固定速度命令：前后 m/s、侧向 m/s、转向 rad/s。")
    parser.add_argument("--duration", type=float, default=None, help="仿真时长 s，默认取配置的回合时长。")
    parser.add_argument("--physics-dt", type=float, default=0.002, help="物理步长 s，须能整除策略周期；默认 0.002。")
    parser.add_argument("--armature", type=float, default=None,
                        help="覆盖配置中的转子惯量 kg·m²，例如 0 表示宇树 MJCF 原值。")
    parser.add_argument("--output", type=Path, default=None, help="把指标写成 JSON 文件。")
    parser.add_argument("--csv", type=Path, default=None, help="逐策略步记录速度、高度、倾角等，写成 CSV。")
    parser.add_argument("--video", type=Path, default=None, help="录制 MP4（离屏渲染，跟随机器人）。")
    parser.add_argument("--video-size", type=int, nargs=2, default=[640, 360], metavar=("W", "H"),
                        help="视频分辨率；CPU 软件渲染时 640×360 录 10 s 约 1 分钟，1280×720 约 4 分钟。")
    return parser.parse_args()


class VideoRecorder:
    """离屏渲染并编码 MP4，相机跟随根连杆；每个策略步一帧。"""

    def __init__(self, sim: Deployment, path: Path, width: int, height: int):
        import imageio.v2 as imageio

        mujoco, model = sim.mujoco, sim.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.sim = sim
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = sim.root_id
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.0, 135.0, -15.0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(str(path), fps=round(1.0 / sim.policy_dt), macro_block_size=1)

    def capture(self) -> None:
        self.renderer.update_scene(self.sim.data, self.camera)
        self.writer.append_data(self.renderer.render())

    def close(self) -> None:
        self.writer.close()
        self.renderer.close()


def main() -> None:
    args = parse_args()
    if args.video is not None:
        setup_offscreen_gl()
    try:
        pipeline, config = resolve_inputs(args.export, args.config, args.mjcf)
    except FileNotFoundError as e:
        raise SystemExit(f"错误：{e}") from None
    sim = Deployment(config, pipeline, args.physics_dt, args.armature)
    if sim.command_names.get(args.command_name) != VELOCITY_PARTS:
        raise SystemExit(f"策略没有分量为 {VELOCITY_PARTS} 的命令 {args.command_name}：{sim.command_names}")
    command = np.array(args.command, dtype=np.float64)
    commands = {args.command_name: command}
    sim.reset(commands)
    video = None if args.video is None else VideoRecorder(sim, args.video, *args.video_size)

    metrics = {"linear_error": [], "yaw_error": [], "posture_rms": [], "tilt": []}
    csv_rows, fell = [], False
    wall_start = time.time()
    for _ in range(round((args.duration or sim.config.episode_length_s) / sim.policy_dt)):
        # 指标在策略步之前采样，与 Isaac Lab 中的评估相同。
        s = sim.state()
        metrics["linear_error"].append(np.linalg.norm(s.lin_vel_b[:2] - command[:2]))
        metrics["yaw_error"].append(abs(s.ang_vel_b[2] - command[2]))
        metrics["posture_rms"].append(s.posture_rms)
        metrics["tilt"].append(s.tilt)
        if args.csv is not None:
            csv_rows.append([sim.time, *s.lin_vel_b, s.ang_vel_b[2], s.root_height, s.tilt])
        if video is not None:
            video.capture()
        if sim.step(commands):
            fell = True
            break
    if video is not None:
        video.close()

    mean = {k: round(float(np.mean(v)), 4) for k, v in metrics.items()}
    report = {
        "fell": fell,
        "survived_s": round(len(metrics["tilt"]) * sim.policy_dt, 3),
        "mean_linear_error_m_s": mean["linear_error"],
        "mean_yaw_error_rad_s": mean["yaw_error"],
        "mean_posture_rms_rad": mean["posture_rms"],
        "mean_tilt_rad": mean["tilt"],
        "final_root_xy_m": np.round(sim.data.qpos[0:2], 3).tolist(),
        "command": list(args.command),
        "simulator": f"mujoco {sim.mujoco.__version__} (CPU)",
        "model": str(sim.config.mjcf),
        "physics_dt": sim.physics_dt,
        "decimation": sim.decimation,
        "armature": sim.armature,
        "policy": str(sim.pipeline_yaml),
        "checkpoint": sim.config.source.get("checkpoint"),
        "config": str(sim.config.path),
        "wall_time_s": round(time.time() - wall_start, 2),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerows([round(float(x), 4) for x in row] for row in csv_rows)


if __name__ == "__main__":
    main()
