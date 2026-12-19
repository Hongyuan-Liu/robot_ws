"""固定条件策略评估：作为官方 play 的 --external_callback 回调，统计速度跟踪误差、姿态和失败比例。

做法与 Isaac Lab 3.0 官方教程（SO101 "Train and evaluate"）相同：用官方 play 加载检查点和推理，
回调只负责把环境改成固定评估条件、逐步统计，达到回合数后结束并输出一条 JSON。

用法（在工程目录下；scripts/evaluate.sh 已填好这些参数）：
    scripts/play.sh --viz none --num_envs 16 --checkpoint <绝对路径>/model_N.pt \\
        --external_callback g1_locomotion.evaluation.install --eval_command 0.5 0 0 --eval_episodes 2

评估条件：固定速度命令（整回合不变、无站立环境），关闭速度课程、材质与质量随机化、推扰、观测噪声，
初始位姿和关节速度不随机。指标在每个策略步之前采样，先在回合内按步平均，再对全部完整回合等权平均；
每个环境各计满 --eval_episodes 个回合后结束。结果打印到终端，并写到检查点目录下的 eval/。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class EpisodeQuota:
    """每个环境独立完成指定回合数；完成后继续仿真但不再计分。"""

    def __init__(self, num_envs, quota, step_dt):
        if num_envs < 1 or quota < 1 or step_dt <= 0:
            raise ValueError("num_envs、quota、step_dt 都必须为正")
        self.quota = quota
        self.step_dt = step_dt
        self.episodes = [[] for _ in range(num_envs)]
        # 每行依次累计线速度误差、偏航误差、关节姿态RMS、机体倾角和步数。
        self.running = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(num_envs)]

    @property
    def complete(self):
        return all(len(batch) == self.quota for batch in self.episodes)

    def update(self, linear_error, yaw_error, posture_rms, tilt, done, failed):
        for i, episodes in enumerate(self.episodes):
            if len(episodes) == self.quota:
                continue
            running = self.running[i]
            for column, value in enumerate((linear_error[i], yaw_error[i], posture_rms[i], tilt[i])):
                running[column] += float(value)
            running[4] += 1
            if bool(done[i]):
                means = tuple(running[column] / running[4] for column in range(4))
                episodes.append((*means, running[4] * self.step_dt, bool(failed[i])))
                self.running[i] = [0.0, 0.0, 0.0, 0.0, 0]

    def summary(self):
        """误差指标先在各回合内按步取平均，再对全部完整回合等权取平均；不按回合长短加权。"""
        if not self.complete:
            raise ValueError("还有环境未完成规定回合数，不完整的回合不能参与比较")
        episodes = [episode for batch in self.episodes for episode in batch]
        return {
            "episodes_per_env": [len(batch) for batch in self.episodes],
            "mean_episode_linear_error_m_s": sum(e[0] for e in episodes) / len(episodes),
            "mean_episode_yaw_error_rad_s": sum(e[1] for e in episodes) / len(episodes),
            "mean_episode_posture_rms_rad": sum(e[2] for e in episodes) / len(episodes),
            "mean_episode_tilt_rad": sum(e[3] for e in episodes) / len(episodes),
            "mean_episode_duration_s": sum(e[4] for e in episodes) / len(episodes),
            "failure_fraction": sum(e[5] for e in episodes) / len(episodes),
        }


def apply_eval_conditions(env_cfg, command) -> None:
    """只修改本次评估的配置对象：固定命令，关闭课程、随机化、推扰和噪声。"""
    env_cfg.curriculum.velocity = None
    env_cfg.events.material = env_cfg.events.torso_mass = env_cfg.events.push = None
    env_cfg.events.root_state.params["pose_range"] = {}
    env_cfg.events.joint_state.params["velocity_range"] = (0.0, 0.0)
    env_cfg.observations.policy.enable_corruption = False
    cmd = env_cfg.commands.base_velocity
    cmd.rel_standing_envs = 0.0
    cmd.debug_vis = False
    cmd.ranges.lin_vel_x = (command[0], command[0])
    cmd.ranges.lin_vel_y = (command[1], command[1])
    cmd.ranges.ang_vel_z = (command[2], command[2])
    cmd.resampling_time_range = (env_cfg.episode_length_s, env_cfg.episode_length_s)


def install() -> list[str]:
    """--external_callback 入口：读取评估参数，挂接官方 play；返回留给 Hydra 的其余参数。"""
    import torch  # noqa: PLC0415  回调在 play 解析参数时才运行，此前不导入重型依赖。

    from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: PLC0415

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--eval_command", type=float, nargs=3, default=[0.5, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
    parser.add_argument("--eval_episodes", type=int, default=2, help="每个环境统计的完整回合数。")
    opts, rest = parser.parse_known_args(sys.argv[1:])
    if opts.eval_episodes < 1:
        parser.error("--eval_episodes 必须为正整数")
    run = {}  # play 运行中得到的检查点路径和环境配置，供报告使用

    resolve_checkpoint = play_rsl_rl._resolve_checkpoint
    create_env = play_rsl_rl.create_isaaclab_env

    def resolve_and_record(*args, **kwargs):
        run["checkpoint"] = resolve_checkpoint(*args, **kwargs)
        return run["checkpoint"]

    def create_eval_env(task, env_cfg, args_cli, **kwargs):
        apply_eval_conditions(env_cfg, opts.eval_command)
        run["seed"], run["episode_length_s"] = env_cfg.seed, env_cfg.episode_length_s
        return create_env(task, env_cfg, args_cli, **kwargs)

    class EvalWrapper(play_rsl_rl.RslRlVecEnvWrapper):
        """在官方包装器上逐步统计；配额满后写报告，并以 KeyboardInterrupt 结束官方 play 循环。"""

        def __init__(self, env, **kwargs):
            super().__init__(env, **kwargs)
            self.quota = EpisodeQuota(self.num_envs, opts.eval_episodes, self.unwrapped.step_dt)

        def step(self, actions):
            env = self.unwrapped
            robot = env.scene["robot"]
            target = env.command_manager.get_command("base_velocity")
            linear_error = torch.linalg.vector_norm(robot.data.root_lin_vel_b.torch[:, :2] - target[:, :2], dim=1)
            yaw_error = (robot.data.root_ang_vel_b.torch[:, 2] - target[:, 2]).abs()
            posture = robot.data.joint_pos.torch - robot.data.default_joint_pos.torch
            posture_rms = torch.sqrt(torch.mean(torch.square(posture), dim=1))  # 全关节相对默认姿态，rad
            tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b.torch[:, 2], -1.0, 1.0))  # 直立为 0
            result = super().step(actions)
            # 指标取自本步推进前；done/失败标志取自本步结果，避免读取自动重置后的状态。
            self.quota.update(linear_error.tolist(), yaw_error.tolist(), posture_rms.tolist(), tilt.tolist(),
                              result[2].tolist(), env.reset_terminated.tolist())
            if self.quota.complete:
                self._report()
                raise KeyboardInterrupt  # 官方 run_playback 会把它当作正常结束
            return result

        def _report(self):
            report = dict(self.quota.summary(), command=opts.eval_command, num_envs=self.num_envs,
                          checkpoint=str(run.get("checkpoint")), seed=run.get("seed"),
                          episode_length_s=run.get("episode_length_s"),
                          conditions="fixed command; no curriculum/randomization/push/noise; pre-step sampling")
            text = json.dumps(report, ensure_ascii=False, indent=2)
            print(f"G1_EVAL_RESULT {json.dumps(report, ensure_ascii=False)}")
            if run.get("checkpoint"):
                name = "_".join(f"{v:g}" for v in opts.eval_command)
                out = Path(run["checkpoint"]).parent / "eval" / f"{Path(run['checkpoint']).stem}_cmd_{name}.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text + "\n")
                print(f"[INFO] Evaluation written to: {out}")

    play_rsl_rl._resolve_checkpoint = resolve_and_record
    play_rsl_rl.create_isaaclab_env = create_eval_env
    play_rsl_rl.RslRlVecEnvWrapper = EvalWrapper
    return rest
