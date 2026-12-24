"""鲁棒性评估：作为官方 play 的 --external_callback，一次运行测完一组固定命令和一段命令切换。

环境平均分成 len(FIXED_COMMANDS) + 1 组：前面每组一个固定命令，最后一组按 SWITCH_COMMANDS 每 4 s 切换一次。
每步把命令写进命令项，每个环境只统计第一个回合，开头 1 s（切换组为每段开头 1 s）不计入稳态指标。

两种条件（--robust_mode）：
    nominal：同 evaluation.py，关闭推扰、随机化、观测噪声，初始状态不随机；
    robust：保留训练时的推扰、摩擦和质量随机化、观测噪声、初始位姿随机，只关闭速度课程和站立环境。

速度误差拆成两部分：bias = 稳态平均速度 - 命令（机体系），sway = 水平速度绕自身平均值的 RMS。
用法见 docs/使用说明.md 的"鲁棒性评估"；scripts/evaluate_robust.sh 已填好常用参数。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from g1_locomotion.evaluation import apply_eval_conditions

FIXED_COMMANDS = (
    (0.5, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (-0.5, 0.0, 0.0),
    (0.0, 0.3, 0.0),
    (0.0, -0.3, 0.0),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.5),
    (0.0, 0.0, 1.0),
    (0.5, 0.0, 0.5),
)
SWITCH_COMMANDS = ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.3, -0.5))
SWITCH_PERIOD_S = 4.0
WARMUP_S = 1.0
SETTLE_TOLERANCE = (0.15, 0.2)  # 切换后"跟上"的判据：线速度误差 m/s、转向误差 rad/s


def apply_robust_conditions(env_cfg) -> None:
    """保留训练时的扰动；只关闭速度课程和站立环境，命令改由评估每步写入。"""
    env_cfg.curriculum.velocity = None
    cmd = env_cfg.commands.base_velocity
    cmd.rel_standing_envs = 0.0
    cmd.debug_vis = False
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (env_cfg.episode_length_s, env_cfg.episode_length_s)


def group_commands(group_size, step, period_steps, like):
    """当前步每个环境的命令，形状 (组数 × group_size, 3)；like 提供 dtype 和 device。"""
    segment = min(step // period_steps, len(SWITCH_COMMANDS) - 1)
    commands = [*FIXED_COMMANDS, SWITCH_COMMANDS[segment]]
    return like.new_tensor(commands).repeat_interleave(group_size, dim=0)


def split_error(velocity, command):
    """velocity (T, m, 3) 为机体系 (vx, vy, wz)。返回平均速度 (m, 3)、偏差 (m, 3)、水平晃动 RMS (m,)。"""
    mean = velocity.mean(dim=0)
    bias = mean - velocity.new_tensor(command)
    sway = (velocity[..., :2] - mean[:, :2]).norm(dim=-1).square().mean(dim=0).sqrt()
    return mean, bias, sway


def settle_steps(velocity, command, tolerance=SETTLE_TOLERANCE):
    """velocity (T, m, 3)：各环境速度第一次进入容差的步数 (m,)，始终没进入为 nan。"""
    target = velocity.new_tensor(command)
    within = ((velocity[..., :2] - target[:2]).norm(dim=-1) < tolerance[0]) & (
        (velocity[..., 2] - target[2]).abs() < tolerance[1]
    )
    first = within.float().argmax(dim=0).float()
    return first.masked_fill(~within.any(dim=0), math.nan)


def summarize(velocity, slip, saturation, fell_at, group_size, step_dt):
    """汇总全部组。velocity (T, n, 3)，slip/saturation (T, n)，fell_at (n,) 为倒地步数（未倒地为 -1）。

    稳态指标只统计没有倒地的环境。
    """
    warmup = round(WARMUP_S / step_dt)
    period = round(SWITCH_PERIOD_S / step_dt)
    survived = fell_at < 0

    def stats(ids, t0, t1, command):
        alive = ids[survived[ids]]
        result = {"command": list(command), "survivors": int(alive.numel())}
        if alive.numel() == 0:
            return result
        v = velocity[t0:t1, alive]
        mean, bias, sway = split_error(v, command)
        result.update(
            mean_velocity=[round(x, 4) for x in mean.mean(dim=0).tolist()],
            bias=[round(x, 4) for x in bias.mean(dim=0).tolist()],
            bias_xy_std_across_envs=round(float(bias[:, :2].norm(dim=1).std()) if alive.numel() > 1 else 0.0, 4),
            sway_rms=round(float(sway.mean()), 4),
            linear_error=round(float((v[..., :2] - v.new_tensor(command[:2])).norm(dim=-1).mean()), 4),
            yaw_error=round(float((v[..., 2] - command[2]).abs().mean()), 4),
            foot_slip=round(float(slip[t0:t1, alive].mean()), 4),
            torque_saturation=round(float(saturation[t0:t1, alive].mean()), 5),
        )
        return result

    def group_ids(index):
        return fell_at.new_tensor(range(index * group_size, (index + 1) * group_size))

    steps = velocity.shape[0]
    fixed = []
    for index, command in enumerate(FIXED_COMMANDS):
        ids = group_ids(index)
        fixed.append({**stats(ids, warmup, steps, command), "fall_fraction": float((~survived[ids]).float().mean())})
    ids = group_ids(len(FIXED_COMMANDS))
    segments = []
    for index, command in enumerate(SWITCH_COMMANDS):
        t0, t1 = index * period, min((index + 1) * period, steps)
        if t0 >= steps:
            break
        segment = stats(ids, t0 + warmup, t1, command)
        alive = ids[survived[ids]]
        if index > 0 and alive.numel():
            segment["settle_s_median"] = round(
                float(settle_steps(velocity[t0:t1, alive], command).nanmedian()) * step_dt, 3
            )
        segments.append(segment)
    fell = fell_at[ids]
    switch = {
        "fall_fraction": float((~survived[ids]).float().mean()),
        "fell_at_s": [round(float(x) * step_dt, 2) for x in fell[fell >= 0]],
        "segments": segments,
    }
    return {"fixed": fixed, "switch": switch}


def install() -> list[str]:
    """--external_callback 入口：读取评估参数，挂接官方 play；返回留给 Hydra 的其余参数。"""
    import torch  # noqa: PLC0415  回调在 play 解析参数时才运行，此前不导入重型依赖。

    from isaaclab.managers import SceneEntityCfg  # noqa: PLC0415

    from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: PLC0415

    from g1_locomotion.assets.g1 import FEET_NAMES  # noqa: PLC0415

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--robust_mode", choices=["nominal", "robust"], default="robust")
    opts, rest = parser.parse_known_args(sys.argv[1:])
    run = {}

    resolve_checkpoint = play_rsl_rl._resolve_checkpoint
    create_env = play_rsl_rl.create_isaaclab_env

    def resolve_and_record(*args, **kwargs):
        run["checkpoint"] = resolve_checkpoint(*args, **kwargs)
        return run["checkpoint"]

    def create_eval_env(task, env_cfg, args_cli, **kwargs):
        if opts.robust_mode == "nominal":
            apply_eval_conditions(env_cfg, (0.0, 0.0, 0.0))
        else:
            apply_robust_conditions(env_cfg)
        run["seed"] = env_cfg.seed
        return create_env(task, env_cfg, args_cli, **kwargs)

    class RobustEvalWrapper(play_rsl_rl.RslRlVecEnvWrapper):
        """每步写入命令并记录速度、脚底滑动、力矩饱和；一个回合后写报告，以 KeyboardInterrupt 结束官方 play。"""

        def __init__(self, env, **kwargs):
            super().__init__(env, **kwargs)
            groups = len(FIXED_COMMANDS) + 1
            if self.num_envs % groups:
                raise ValueError(f"--num_envs 必须是 {groups} 的整数倍，每组环境数相同")
            self.group_size = self.num_envs // groups
            self.step_dt = self.unwrapped.step_dt
            self.period = round(SWITCH_PERIOD_S / self.step_dt)
            self.total = int(self.unwrapped.max_episode_length) - 1  # 在第一次超时之前结束
            self.step_count = 0
            self.fell_at = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.unwrapped.device)
            self.alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.unwrapped.device)
            self.velocity, self.slip, self.saturation = [], [], []
            sensor = SceneEntityCfg("contact_forces", body_names=FEET_NAMES, preserve_order=True)
            feet = SceneEntityCfg("robot", body_names=FEET_NAMES, preserve_order=True)
            sensor.resolve(self.unwrapped.scene)
            feet.resolve(self.unwrapped.scene)
            self.sensor_feet, self.robot_feet = sensor.body_ids, feet.body_ids

        def step(self, actions):
            env = self.unwrapped
            robot = env.scene["robot"]
            data = robot.data
            command = env.command_manager.get_term("base_velocity").vel_command_b
            command[:] = group_commands(self.group_size, self.step_count, self.period, command)
            self.velocity.append(torch.cat([data.root_lin_vel_b.torch[:, :2], data.root_ang_vel_b.torch[:, 2:3]], 1))
            contact = env.scene.sensors["contact_forces"].data.current_contact_time.torch[:, self.sensor_feet] > 0
            foot_speed = data.body_lin_vel_w.torch[:, self.robot_feet, :2].norm(dim=-1)
            self.slip.append((foot_speed * contact).sum(1) / contact.sum(1).clamp(min=1))  # 着地脚的平均水平速度
            torque = robot.actuators.applied_effort.torch
            self.saturation.append((torque.abs() >= 0.98 * data.joint_effort_limits.torch).float().mean(1))
            result = super().step(actions)
            # 指标取自本步推进前；倒地标志取自本步结果。每个环境只记第一次倒地。
            fell = result[2].bool() & env.reset_terminated.bool() & self.alive
            self.fell_at[fell] = self.step_count
            self.alive &= ~result[2].bool()
            self.step_count += 1
            if self.step_count >= self.total:
                self._report()
                raise KeyboardInterrupt  # 官方 run_playback 会把它当作正常结束
            return result

        def _report(self):
            report = summarize(
                torch.stack(self.velocity),
                torch.stack(self.slip),
                torch.stack(self.saturation),
                self.fell_at,
                self.group_size,
                self.step_dt,
            )
            report.update(
                mode=opts.robust_mode,
                envs_per_group=self.group_size,
                checkpoint=str(run.get("checkpoint")),
                seed=run.get("seed"),
                duration_s=self.total * self.step_dt,
            )
            print(f"G1_ROBUST_RESULT {json.dumps(report, ensure_ascii=False)}")
            if run.get("checkpoint"):
                checkpoint = Path(run["checkpoint"])
                out = (
                    checkpoint.parent
                    / "eval"
                    / f"{checkpoint.stem}_robust_{opts.robust_mode}_seed{run.get('seed')}.json"
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                print(f"[INFO] Evaluation written to: {out}")

    play_rsl_rl._resolve_checkpoint = resolve_and_record
    play_rsl_rl.create_isaaclab_env = create_eval_env
    play_rsl_rl.RslRlVecEnvWrapper = RobustEvalWrapper
    return rest
