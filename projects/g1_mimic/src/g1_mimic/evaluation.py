"""完整播放评估：作为官方 play 的 --external_callback 回调，统计每个机器人能否跳完整段动作。

做法与 g1_locomotion 的评估相同：官方 play 负责加载检查点和推理，回调只换掉环境包装器，逐步记录。
评估条件就是 play_mode：从第 0 帧开始、不推扰，其余随机化与训练相同。所有机器人同时从第 0 帧
开始播放 T-1 步（整段动作），记录每个机器人第一次触发失败终止的帧和原因；失败后机器人会从第 0 帧
重新开始，但不再计分。

用法（在工程目录下；scripts/evaluate.sh 已填好这些参数）：
    scripts/play.sh --viz none --num_envs 32 --checkpoint <绝对路径>/model_N.pt \\
        --external_callback g1_mimic.evaluation.install

结果打印为一行 G1_MIMIC_EVAL_RESULT JSON，并写到检查点目录下的 eval/。
"""

from __future__ import annotations

import json
from pathlib import Path


class FirstFailure:
    """记录每个机器人第一次失败的帧号和终止原因。"""

    def __init__(self, num_envs: int, total_frames: int, fps: float):
        if num_envs < 1 or total_frames < 2 or fps <= 0:
            raise ValueError("num_envs、fps 必须为正，total_frames 至少为 2")
        self.num_envs, self.total_frames, self.fps = num_envs, total_frames, fps
        self.first_frame: list[int | None] = [None] * num_envs
        self.reasons: dict[str, int] = {}

    def update(self, frames, failed, reasons) -> None:
        """frames：本步推进前的帧号；failed：本步失败终止；reasons：终止项名 → 各机器人是否触发。"""
        for i in range(self.num_envs):
            if self.first_frame[i] is not None or not bool(failed[i]):
                continue
            self.first_frame[i] = int(frames[i])
            for name, hit in reasons.items():
                if bool(hit[i]):
                    self.reasons[name] = self.reasons.get(name, 0) + 1

    def summary(self) -> dict:
        fails = sorted(f for f in self.first_frame if f is not None)
        return {
            "completed": self.num_envs - len(fails),
            "num_envs": self.num_envs,
            "motion_seconds": round((self.total_frames - 1) / self.fps, 2),
            "failure_times_s": [round(f / self.fps, 2) for f in fails],
            "first_failure_reasons": self.reasons,
        }


def install() -> list[str]:
    """--external_callback 入口：挂接官方 play；返回留给 Hydra 的其余参数。"""
    import sys  # noqa: PLC0415

    # 回调在 play 解析参数时才运行，此前不导入重型依赖。
    from isaaclab_rl.entrypoints.backends import play_rsl_rl  # noqa: PLC0415

    run = {}
    resolve_checkpoint = play_rsl_rl._resolve_checkpoint

    def resolve_and_record(*args, **kwargs):
        run["checkpoint"] = resolve_checkpoint(*args, **kwargs)
        return run["checkpoint"]

    class EvalWrapper(play_rsl_rl.RslRlVecEnvWrapper):
        """在官方包装器上逐步记录；播完整段动作后写报告，并以 KeyboardInterrupt 结束官方 play 循环。"""

        def __init__(self, env, **kwargs):
            super().__init__(env, **kwargs)
            base = self.unwrapped
            self.cmd = base.command_manager.get_term("motion")
            if not self.cmd.cfg.start_from_first_frame:
                raise RuntimeError("评估需要从第 0 帧开始：请用 play_mode（不要加 --train_env_cfg）")
            # 重置不会触发命令计算，对齐后的目标位姿要到下一步才更新；先算一次，避免第一步误判失败。
            base.command_manager.compute(dt=base.step_dt)
            self.steps = 0
            self.tracker = FirstFailure(self.num_envs, self.cmd.motion.time_step_total, 1.0 / base.step_dt)

        def step(self, actions):
            base = self.unwrapped
            frames = self.cmd.time_steps.clone()
            result = super().step(actions)
            terms = base.termination_manager
            reasons = {name: terms.get_term(name) for name in terms.active_terms}
            self.tracker.update(
                frames.tolist(), base.reset_terminated.tolist(), {k: v.tolist() for k, v in reasons.items()}
            )
            self.steps += 1
            if self.steps >= self.tracker.total_frames - 1:
                self._report()
                raise KeyboardInterrupt  # 官方 run_playback 会把它当作正常结束
            return result

        def _report(self):
            report = dict(self.tracker.summary(), checkpoint=str(run.get("checkpoint")))
            print(f"G1_MIMIC_EVAL_RESULT {json.dumps(report, ensure_ascii=False)}")
            if run.get("checkpoint"):
                out = Path(run["checkpoint"]).parent / "eval" / f"{Path(run['checkpoint']).stem}_full_motion.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
                print(f"[INFO] Evaluation written to: {out}")

    play_rsl_rl._resolve_checkpoint = resolve_and_record
    play_rsl_rl.RslRlVecEnvWrapper = EvalWrapper
    return sys.argv[1:]
