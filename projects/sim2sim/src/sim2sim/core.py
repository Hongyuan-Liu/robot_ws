"""sim2sim 通用核心：在 CPU 版 MuJoCo 中运行 Isaac Lab LEAPP 导出的策略，相当于一份最小部署程序。

不导入 Isaac Lab，也不针对具体机器人或任务。需要两样输入：
- LEAPP 导出目录里的 YAML（isaaclab leapp export）：ONNX 内含观测处理、动作处理和 PD 增益，
  YAML 说明每个输入从哪里取（isaaclab_connection）、哪些输出要回接为下次的输入（feedback_flow）。
  部署包由官方 LEAPP 运行时 InferenceManager 运行（与 isaaclab leapp deploy 相同），本模块只负责
  按 isaaclab_connection 从 MuJoCo 读取输入、把输出的目标角和 kp/kd 变成力矩；
- 部署配置 deploy_config.yaml（由 DeployConfig 读取）：LEAPP 不导出的设置，由训练工程导出时
  从训练配置自动生成，与 LEAPP 导出在同一目录；机器人模型按其中的模型名在 robots/ 下找同名 MJCF，
  也可以直接指定 MJCF 文件。

控制流程：
1. 重置：根部放在配置的高度、不旋转，关节放在复位角度，回接输入恢复初始值。
2. 每个策略周期（1 / 导出频率）：按 isaaclab_connection 从 MuJoCo 读状态和命令，运行 ONNX，
   得到关节目标角和 kp/kd。
3. 两次决策之间推进若干物理步，每步按 τ = kp·(目标角 − 当前角) − kd·当前角速度 施加力矩；
   力矩上限取部署配置（训练时的值），未给出的关节用 MJCF 的 actuatorfrcrange。
4. 根部过低或倾斜过大即判定倒地。

要求：MJCF 的第一个关节是根连杆的自由关节（据此确定根连杆）；策略控制的每个关节恰好有一个 motor，按关节名对应。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import yaml
from leapp import InferenceManager

ROBOTS_DIR = Path(__file__).resolve().parents[2] / "robots"
DEPLOY_CONFIG = "deploy_config.yaml"


def setup_offscreen_gl() -> None:
    """为离屏渲染选择 OpenGL 后端；须在 import mujoco 之前调用，只有录视频时需要。

    默认用 EGL。设置 SOFTWARE_GL=1 时改用 Mesa 的 CPU 软件渲染器 llvmpipe，
    用于没有安装 NVIDIA OpenGL/EGL 库的机器。
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    if os.environ.get("SOFTWARE_GL") != "1":
        return
    for name in ("DISPLAY", "WAYLAND_DISPLAY"):
        os.environ.pop(name, None)
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    # 不指定 MUJOCO_EGL_DEVICE_ID：MuJoCo 依次尝试各个 EGL 设备，显卡设备无权限时会落到 Mesa 软件设备。


def find_pipeline(path: Path | str) -> Path:
    """找到 LEAPP 导出的 YAML。path 是导出目录（训练工程 scripts/export.sh 生成），或其中的 YAML 本身。"""
    path = Path(path)
    if path.is_file():
        return path
    # LEAPP 导出的特征：同一目录下有同名的 .yaml 和 .onnx。
    found = [f for f in sorted(path.glob("*.yaml")) if f.with_suffix(".onnx").is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"{path} 不是 LEAPP 导出目录：应恰好有一对同名的 .yaml 和 .onnx，"
                                "由训练工程的 scripts/export.sh 生成（如 <运行目录>/<任务名>/）。")
    return found[0]


def resolve_inputs(export: Path | str, config: Path | str | None = None,
                   mjcf: Path | str | None = None) -> tuple[Path, DeployConfig]:
    """命令行入口共用：找到 LEAPP 导出；未指定部署配置时用导出目录里的 deploy_config.yaml，
    未指定 MJCF 时按部署配置里的模型名在 robots/ 下找。"""
    pipeline = find_pipeline(export)
    config = Path(config) if config is not None else pipeline.parent / DEPLOY_CONFIG
    if not config.is_file():
        raise FileNotFoundError(f"没有部署配置 {config}；在训练工程中重新运行 scripts/export.sh 会生成它。")
    return pipeline, DeployConfig.load(config, mjcf)


@dataclass(frozen=True)
class DeployConfig:
    """部署配置 deploy_config.yaml：机器人和任务一侧、LEAPP 不导出的设置。"""

    path: Path
    mjcf: Path  # 绝对路径
    root_height: float  # 复位时根连杆的高度，m
    joint_pos: dict[str, float]  # 复位关节角，rad；未列出的关节为 0
    armature: dict[str, float]  # 各关节的转子惯量，kg·m²；未列出的关节保留 MJCF 的值
    effort_limit: dict[str, float]  # 各关节的力矩上限，N·m；未列出的关节保留 MJCF 的值
    min_root_height: float
    max_tilt: float
    episode_length_s: float
    command_ranges: dict[str, dict[str, tuple[float, float]]]  # 命令名 → 分量名 → (下限, 上限)
    source: dict[str, str]  # 导出来源：检查点、训练运行、导出时间；旧的部署配置没有这一项

    @classmethod
    def load(cls, path: Path | str, mjcf: Path | str | None = None) -> DeployConfig:
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text())
        robot, termination = raw["robot"], raw["termination"]
        return cls(
            path=path,
            source={k: str(v) for k, v in (raw.get("source") or {}).items()},
            mjcf=Path(mjcf).resolve() if mjcf is not None else cls.find_mjcf(robot["model"]),
            root_height=float(robot["root_height"]),
            joint_pos={k: float(v) for k, v in (robot.get("joint_pos") or {}).items()},
            armature={k: float(v) for k, v in (robot.get("armature") or {}).items()},
            effort_limit={k: float(v) for k, v in (robot.get("effort_limit") or {}).items()},
            min_root_height=float(termination["min_root_height"]),
            max_tilt=float(termination["max_tilt_rad"]),
            episode_length_s=float(raw["episode_length_s"]),
            command_ranges={
                name: {part: (float(lo), float(hi)) for part, (lo, hi) in parts.items()}
                for name, parts in (raw.get("commands") or {}).items()
            },
        )

    @staticmethod
    def find_mjcf(model: str) -> Path:
        """在 robots/ 下找与训练用模型同名的 .xml。"""
        found = sorted(ROBOTS_DIR.glob(f"*/{model}.xml"))
        if len(found) != 1:
            raise FileNotFoundError(f"robots/ 下应恰好有一个 {model}.xml（与训练用的模型同名），"
                                    f"实际 {[str(f) for f in found]}。")
        return found[0]


@dataclass
class RobotState:
    """一个策略步之前的机器人状态，用于计算指标、记录 CSV 和界面显示。"""

    lin_vel_b: np.ndarray  # 根连杆质心的线速度，根连杆坐标系，m/s（与 Isaac Lab 的 root_lin_vel_b 相同）
    ang_vel_b: np.ndarray  # 根连杆角速度，根连杆坐标系，rad/s
    root_height: float  # 根连杆原点高度，m
    tilt: float  # 机体 Z 轴与世界竖直向上的夹角，rad
    posture_rms: float  # 受控关节相对复位角度的均方根误差，rad


class Deployment:
    """按部署配置加载 MJCF，运行 LEAPP 策略；reset() 后反复调用 step() 推进一个策略周期。

    armature 给出时，所有受控关节的转子惯量都改为该值，覆盖配置；
    model 可传入已编译的 MjModel（例如查看器加了相机的版本），
    此时不再从配置的 MJCF 加载。
    """

    def __init__(self, config: DeployConfig, pipeline_yaml: Path, physics_dt: float = 0.002,
                 armature: float | None = None, model=None):
        import mujoco  # 调用方可能需要先设置 OpenGL 环境变量，所以延迟导入

        self.mujoco = mujoco
        self.config = config
        self.pipeline_yaml = Path(pipeline_yaml)
        self.policy = InferenceManager(str(self.pipeline_yaml))  # 官方 LEAPP 运行时
        # 各张量的说明（形状、类型、isaaclab_connection、element_names），键为 "模型名/张量名"，与运行时一致。
        self.specs = {f"{node}/{x['name']}": x for node, desc in self.policy.models.items()
                      for x in (*desc["inputs"], *desc["outputs"])}
        self.policy_dt = 1.0 / float(self.policy.pipeline["configs"]["frequency"])
        self.physics_dt = physics_dt
        self.decimation = round(self.policy_dt / physics_dt)
        if abs(self.decimation * physics_dt - self.policy_dt) > 1e-9:
            raise ValueError(f"物理步长 {physics_dt} 不能整除策略周期 {self.policy_dt}。")

        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(config.mjcf))
        if self.model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("MJCF 的第一个关节应是根连杆的自由关节。")
        self.model.opt.timestep = physics_dt
        self.data = mujoco.MjData(self.model)
        self.root_id = int(self.model.jnt_bodyid[0])  # 根连杆：自由关节所在的连杆
        self.root_com = self.model.body_ipos[self.root_id].copy()  # 根连杆质心在其自身坐标系中的位置

        self.target_name, self.kp_name, self.kd_name = map(self._output_by_kind, ("target/joint/position", "kp", "kd"))
        self.joint_names = list(self.specs[self.target_name]["element_names"][0])
        self._map_joints()
        if armature is not None:
            self.model.dof_armature[self.dof_adr] = armature
        else:
            for name, dof in zip(self.joint_names, self.dof_adr, strict=True):
                if name in config.armature:
                    self.model.dof_armature[dof] = config.armature[name]
        # 实际生效的转子惯量：各关节相同时记一个数，否则按关节顺序记列表（用于结果记录和界面显示）。
        values = self.model.dof_armature[self.dof_adr]
        self.armature = float(values[0]) if np.all(values == values[0]) else values.tolist()
        for name, jid in zip(self.joint_names, self.jnt_id, strict=True):
            if name in config.effort_limit:  # MuJoCo 每步按关节的 actuatorfrcrange 截断电机力矩
                self.model.jnt_actfrclimited[jid] = 1
                self.model.jnt_actfrcrange[jid] = [-config.effort_limit[name], config.effort_limit[name]]
        self._build_readers()
        self.commands = {name: np.zeros(len(parts)) for name, parts in self.command_names.items()}

    @property
    def policy_name(self) -> str:
        return ", ".join(self.policy.models)

    def _output_by_kind(self, kind: str) -> str:
        names = [n for n in self.policy.outputs if self.specs[n].get("kind") == kind]
        if len(names) != 1:
            raise ValueError(f"LEAPP 输出中 kind={kind} 的项应恰好一个，实际 {names}。")
        return names[0]

    def _map_joints(self) -> None:
        """按 LEAPP 给出的关节顺序，找到每个关节在 MJCF 中的 qpos、qvel 地址和 motor。"""
        mujoco, model = self.mujoco, self.model
        jnt_id, qpos_adr, dof_adr, act_id = [], [], [], []
        for name in self.joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"MJCF 中没有关节 {name}。")
            motors = [a for a in range(model.nu)
                      if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[a, 0] == jid]
            if len(motors) != 1:
                raise ValueError(f"关节 {name} 应恰好有一个 motor，实际 {len(motors)} 个。")
            jnt_id.append(jid)
            qpos_adr.append(model.jnt_qposadr[jid])
            dof_adr.append(model.jnt_dofadr[jid])
            act_id.append(motors[0])
        self.jnt_id, self.qpos_adr, self.dof_adr, self.act_id = map(np.array, (jnt_id, qpos_adr, dof_adr, act_id))

        unknown = set(self.config.joint_pos) - set(self.joint_names)
        if unknown:
            raise ValueError(f"复位姿态中有策略不控制的关节：{sorted(unknown)}")
        self.default_pos = np.array([self.config.joint_pos.get(n, 0.0) for n in self.joint_names])

    def _build_readers(self) -> None:
        """按每个外部输入的 isaaclab_connection 选定读取方法；命令输入记下各分量名。"""
        self.command_names: dict[str, list[str]] = {}
        self.readers = {}
        for name in self.policy.inputs:
            spec = self.specs[name]
            connection = spec.get("isaaclab_connection", "")
            kind, *rest = connection.split(":")
            elements = list(spec["element_names"][0])
            if kind == "command":
                self.command_names[rest[0]] = elements
                self.readers[name] = lambda s, cmd=rest[0]: s.commands[cmd]
            elif kind == "state" and len(rest) == 2 and rest[0] == "robot" and rest[1] in self._STATE_READERS:
                if rest[1].startswith("joint_") and elements != self.joint_names:
                    raise ValueError(f"输入 {name} 的关节顺序与输出不同。")
                if rest[1] == "root_quat_w":
                    self.quat_index = np.array([["qw", "qx", "qy", "qz"].index(e) for e in elements])
                self.readers[name] = self._STATE_READERS[rest[1]]
            else:
                raise ValueError(f"不支持的 LEAPP 输入 {name}（{connection}）；"
                                 "需要在 Deployment._STATE_READERS 中补充读取方法。")

    # Isaac Lab 机器人数据属性 → 从 MuJoCo 读取的方法。与 Isaac Lab 相同：位置和姿态取根连杆原点，
    # 线速度取根连杆质心。自由关节的 qpos[3:7] 是 (w,x,y,z) 四元数，qvel[3:6] 是根连杆坐标系下的角速度。
    _STATE_READERS: ClassVar[dict] = {
        "root_pos_w": lambda s: s.data.qpos[0:3],
        "root_quat_w": lambda s: s.data.qpos[3:7][s.quat_index],
        "root_lin_vel_w": lambda s: s.root_lin_vel_w(),
        "root_lin_vel_b": lambda s: s.root_rotation().T @ s.root_lin_vel_w(),
        "root_ang_vel_w": lambda s: s.root_rotation() @ s.data.qvel[3:6],
        "root_ang_vel_b": lambda s: s.data.qvel[3:6],
        "projected_gravity_b": lambda s: s.root_rotation().T @ np.array([0.0, 0.0, -1.0]),
        "joint_pos": lambda s: s.data.qpos[s.qpos_adr],
        "joint_vel": lambda s: s.data.qvel[s.dof_adr],
    }

    # ---- 状态读取
    @property
    def time(self) -> float:
        return float(self.data.time)

    def root_rotation(self) -> np.ndarray:
        rot = np.zeros(9)
        self.mujoco.mju_quat2Mat(rot, self.data.qpos[3:7])
        return rot.reshape(3, 3)

    def root_lin_vel_w(self) -> np.ndarray:
        """根连杆质心的世界线速度：v_原点 + ω × (R · r_质心)。

        自由关节的 qvel[0:3] 是连杆原点的速度，而 Isaac Lab 的 root_lin_vel_* 是质心速度。
        只用当前的 qpos、qvel 计算，不依赖 mj_step 后尚未更新的派生量（如 cvel）。
        """
        rot = self.root_rotation()
        return self.data.qvel[0:3] + np.cross(rot @ self.data.qvel[3:6], rot @ self.root_com)

    def state(self) -> RobotState:
        rot = self.root_rotation()
        return RobotState(
            lin_vel_b=rot.T @ self.root_lin_vel_w(),
            ang_vel_b=self.data.qvel[3:6].copy(),
            root_height=float(self.data.qpos[2]),
            tilt=float(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))),
            posture_rms=float(np.sqrt(np.mean((self.data.qpos[self.qpos_adr] - self.default_pos) ** 2))),
        )

    def fallen(self) -> bool:
        s = self.state()
        return s.root_height < self.config.min_root_height or s.tilt > self.config.max_tilt

    # ---- 控制
    def set_commands(self, commands: dict[str, np.ndarray] | None) -> None:
        for name, value in (commands or {}).items():
            value = np.asarray(value, dtype=np.float64)
            if value.shape != self.commands[name].shape:
                raise ValueError(f"命令 {name} 应有 {self.commands[name].shape[0]} 个分量。")
            self.commands[name] = value

    def reset(self, commands: dict[str, np.ndarray] | None = None) -> None:
        """回到复位状态：根部在配置高度、不旋转，关节在复位角度，速度和时间为 0，回接输入恢复初始值。"""
        self.mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, self.config.root_height]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qpos_adr] = self.default_pos
        self.mujoco.mj_forward(self.model, self.data)
        self.set_commands(commands)
        self.policy.reset()

    def step(self, commands: dict[str, np.ndarray] | None = None) -> bool:
        """推进一个策略周期，新命令从本次决策起生效；返回本周期结束时是否倒地。"""
        self.set_commands(commands)
        inputs = {}
        for name, read in self.readers.items():
            spec = self.specs[name]
            inputs[name] = torch.as_tensor(np.asarray(read(self), dtype=spec["dtype"])).reshape(spec["shape"])
        with torch.inference_mode():
            outs = self.policy.run_policy(inputs)
        target, kp, kd = (outs[n][0].double().numpy() for n in (self.target_name, self.kp_name, self.kd_name))
        qpos, qvel = self.data.qpos, self.data.qvel  # MjData 的数组视图，随仿真更新
        for _ in range(self.decimation):
            self.data.ctrl[self.act_id] = kp * (target - qpos[self.qpos_adr]) - kd * qvel[self.dof_adr]
            self.mujoco.mj_step(self.model, self.data)
        return self.fallen()
