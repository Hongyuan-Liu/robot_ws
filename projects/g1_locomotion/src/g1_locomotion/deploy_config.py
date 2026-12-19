"""从训练配置生成部署配置 deploy_config.yaml，写到 LEAPP 导出目录，供 sim2sim 等部署端使用。

LEAPP 只导出策略本身（观测处理、网络、动作处理、PD 增益）。部署端还需要复位姿态、转子惯量、
力矩上限、倒地判定、回合时长和命令范围，这些都在训练配置里，这里原样读出，部署端就不必手写，也不必导入 Isaac Lab。
同时记下导出用的检查点和导出时间，部署包复制到别处后仍能查到来源。
只读取配置，不启动仿真。由 scripts/export.sh 在官方导出之后调用，检查点取官方导出实际加载的文件：

    python -m g1_locomotion.deploy_config --task G1Locomotion-Velocity-Flat-G1 --checkpoint <绝对路径>/model_N.pt

LEAPP 导出目录是检查点所在目录下的 <任务名>/（官方导出的固定位置）。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import yaml

# 终止项函数名 → (参数名, 部署配置中的键)。其他终止项（如超时）部署端不需要。
TERMINATIONS = {
    "root_height_below_minimum": ("minimum_height", "min_root_height"),
    "bad_orientation": ("limit_angle", "max_tilt_rad"),
}


def build(task: str, checkpoint: Path) -> dict:
    from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values

    from isaaclab_tasks.utils.hydra import resolve_task_config

    import g1_locomotion.tasks  # noqa: F401  注册本工程任务

    # play_mode=True：命令范围取演示模式的完整范围，与 isaaclab play 一致。
    env_cfg, _ = resolve_task_config(task, None, play_mode=True, overrides=[])

    # 关节名和顺序以 LEAPP 导出为准。
    pipeline = yaml.safe_load((checkpoint.parent / task / f"{task}.yaml").read_text())
    outputs = next(iter(pipeline["models"].values()))["outputs"]
    target = next(o for o in outputs if o.get("kind") == "target/joint/position")
    joints = list(target["element_names"][0])

    robot = env_cfg.scene.robot
    joint_pos = dict.fromkeys(joints, 0.0)
    _, names, values = resolve_matching_names_values(dict(robot.init_state.joint_pos), joints)
    joint_pos.update(zip(names, values, strict=True))

    # 执行器组里按关节设置的量：转子惯量、力矩上限（隐式 PD 在仿真中生效的是 joint_effort_limit）。
    armature, effort_limit = {}, {}
    for actuator in robot.actuators.values():
        _, group = resolve_matching_names(actuator.joint_names_expr, joints)
        for value, out in ((actuator.armature, armature), (actuator.joint_effort_limit, effort_limit)):
            if isinstance(value, dict):
                _, names, values = resolve_matching_names_values(value, group)
                out.update(zip(names, values, strict=True))
            elif value is not None:
                out.update(dict.fromkeys(group, value))

    termination = {}
    for term in vars(env_cfg.terminations).values():
        if term.func.__name__ in TERMINATIONS:
            param, key = TERMINATIONS[term.func.__name__]
            termination[key] = float(term.params[param])

    commands = {}
    for name, cmd in vars(env_cfg.commands).items():
        ranges = getattr(cmd, "ranges", None)
        if ranges is None:
            continue
        commands[name] = {part: tuple(float(v) for v in value) for part, value in vars(ranges).items()
                          if isinstance(value, (tuple, list)) and len(value) == 2}

    return {
        "task": task,
        "source": {
            "checkpoint": checkpoint.name,
            "run": checkpoint.parent.name,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        },
        "robot": {
            "model": Path(robot.spawn.usd_path).stem,  # 训练用的 USD 文件名；部署端据此找同名的模型文件
            "root_height": float(robot.init_state.pos[2]),
            "joint_pos": {k: float(v) for k, v in joint_pos.items()},
            "armature": {k: float(armature[k]) for k in joints if k in armature},
            "effort_limit": {k: float(effort_limit[k]) for k in joints if k in effort_limit},
        },
        "termination": termination,
        "episode_length_s": float(env_cfg.episode_length_s),
        "commands": commands,
    }


class _Dumper(yaml.SafeDumper):
    """范围 (下限, 上限) 写成一行 [lo, hi]。"""


_Dumper.add_representer(tuple, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=True))

HEADER = """\
# 部署配置：由训练工程的 scripts/export.sh 从训练配置自动生成，不要手改。
# 单位：长度 m，角度 rad，转子惯量 kg·m²，力矩 N·m，时间 s。关节名和顺序与同目录的 LEAPP 导出一致。
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="导出用的检查点。")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    path = checkpoint.parent / args.task / "deploy_config.yaml"
    text = yaml.dump(build(args.task, checkpoint), Dumper=_Dumper, sort_keys=False, allow_unicode=True)
    path.write_text(HEADER + text)
    print(f"[deploy_config] 已写入 {path.resolve()}")


if __name__ == "__main__":
    main()
