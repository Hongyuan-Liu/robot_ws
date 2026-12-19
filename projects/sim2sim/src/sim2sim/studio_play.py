"""sim2sim 交互演示：用 MuJoCo 4.x 自带的 Studio Web Viewer，在浏览器里查看并用键盘控制策略。

物理和策略都在服务器 CPU 上运行，Studio 把画面和界面推到浏览器，服务器不需要显示器或 GPU。
Studio 默认由 StepControl 插件按实时速度调用 mj_step；这里换成它的子类，每次推进一个策略周期
（Deployment.step：运行策略，再做若干个显式 PD 物理步），与批量评估相同。Studio 的暂停、倍速、重置照常可用。

用法（在 projects/sim2sim 下）：
    scripts/studio.sh <导出目录>
然后在浏览器打开 http://<服务器地址>:8090 ，先点一下三维画面再按键。

命令面板按策略的命令输入自动生成，每个分量一个滑块，范围取部署配置的 commands。
Studio 已把大部分单个字母用作显示开关，所以命令用方向键调整，依次对应前 3 个命令分量
（速度任务即前后、侧向、转向）：
    ↑ / ↓               第 1 个分量 +/-0.1          Shift+← / Shift+→   第 2 个分量 +/-0.1
    ← / →               第 3 个分量 +/-0.1          Shift+X             命令清零
    Shift+R 或 Backspace  重置机器人                 Space               暂停 / 继续
    [ / ]、Esc          切换相机、回到自由相机（默认是跟随根连杆的 "track" 相机）
倒地 1 s 后自动重置。

已知限制：倍速旁的实测值显示 -1%（Studio 只统计它自己 C++ 步进器的速度，不影响运行）；
没有加载 Studio 的历史回放（原生用 ←/→ 逐帧回看），因为它只回放物理状态，不回放策略的回接输入；
方向键因此空出来，用于调整命令。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco.studio import app as studio_app
from mujoco.studio import launch_passive, messages, plugin, step_control, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui

from sim2sim.core import Deployment, resolve_inputs

KEY_STEP = 0.1
AUTO_RESET_S = 1.0
MAX_CATCH_UP = 5  # 一次最多补几个策略周期；落后更多时重新对齐时钟，不追赶


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="LEAPP 导出目录（scripts/export.sh 生成），或其中的 YAML。")
    parser.add_argument("--config", type=Path, default=None, help="部署配置；默认用导出目录里的 deploy_config.yaml。")
    parser.add_argument("--mjcf", type=Path, default=None,
                        help="机器人 MJCF；默认在 robots/ 下找与部署配置中模型名同名的 .xml。")
    parser.add_argument("--physics-dt", type=float, default=0.002, help="物理步长 s；默认 0.002。")
    parser.add_argument("--armature", type=float, default=None, help="覆盖配置中的转子惯量 kg·m²。")
    parser.add_argument("--port", type=int, default=8090, help="Web Viewer 端口。")
    parser.add_argument("--private", action="store_true", help="只允许本机访问（默认局域网可访问）。")
    return parser.parse_args()


def compile_with_tracking_camera(xml_path: Path) -> mujoco.MjModel:
    """在根连杆上加一个只跟随平移的相机 "track"，设为主相机（Studio 加载时对准它）；不影响物理。"""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    model = spec.compile()
    root_body = model.body(int(model.jnt_bodyid[0])).name  # 根连杆：第一个关节（自由关节）所在的连杆
    eye = np.array([2.4, -2.4, 0.9])  # 相对根连杆质心：右前方、略高
    z = eye / np.linalg.norm(eye)  # MuJoCo 相机沿自身 -z 方向看，即看向根连杆
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).ravel())
    spec.body(root_body).add_camera(name="track", mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
                                    pos=eye, quat=quat, fovy=45.0)
    model = spec.compile()
    model.vis.global_.cameraid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
    return model


class CommandSliders:
    """每个命令分量一个滑块，范围取部署配置；values 由界面线程整体替换，仿真线程读取。"""

    def __init__(self, sim: Deployment):
        self.items = []  # (命令名, 分量名, 下限, 上限)，按策略输入的分量顺序
        for name, parts in sim.command_names.items():
            for part in parts:
                try:
                    lo, hi = sim.config.command_ranges[name][part]
                except KeyError as e:
                    raise ValueError(f"部署配置缺少命令范围 commands.{name}.{part}。") from e
                self.items.append((name, part, lo, hi))
        self.values = np.zeros(len(self.items))

    def set(self, index: int, value: float) -> None:
        values = self.values.copy()
        _, _, lo, hi = self.items[index]
        values[index] = float(np.clip(round(value, 2), lo, hi))
        self.values = values

    def commands(self) -> dict[str, np.ndarray]:
        out: dict[str, list[float]] = {}
        for (name, *_), value in zip(self.items, self.values, strict=True):
            out.setdefault(name, []).append(value)
        return {name: np.array(values) for name, values in out.items()}


class PolicyStepper(step_control.StepControl):
    """仿真线程：替换 Studio 默认的 StepControl，按实时速度推进 Deployment.step。"""

    def __init__(self, sim: Deployment, sliders: CommandSliders) -> None:
        super().__init__()
        self.sim, self.sliders = sim, sliders
        self.reset_requested = False  # 界面线程置位，仿真线程处理
        self.falls = 0
        self._restart()

    def _restart(self) -> None:
        self.reset_requested = False
        self.sim.reset(self.sliders.commands())
        self.fell_at = None
        self._clock = None  # (墙钟时间, 仿真时间)：实时节拍的对齐点

    def _advance(self) -> None:
        if self.sim.step(self.sliders.commands()) and self.fell_at is None:
            self.fell_at = self.sim.time
            self.falls += 1

    @messages.handler(priority=messages.Priority.INTERNAL)
    def _on_step(self, _: messages.StepEvent) -> None:  # 覆盖父类：不再调用 mj_step
        if self.reset_requested or (self.fell_at is not None and self.sim.time - self.fell_at > AUTO_RESET_S):
            self._restart()
        sc, now = self.step_control, time.perf_counter()
        if sc.get_pause_state() != step_control.sim.PauseState.UNPAUSED:
            self._clock = None
            if sc.consume_single_step_request():  # 暂停时单步：推进一个策略周期
                self._advance()
        else:
            if self._clock is None:
                self._clock = (now, self.sim.time)
            due = self._clock[1] + (now - self._clock[0]) * sc.get_speed() / 100.0  # 倍速以百分比表示
            periods = int((due - self.sim.time) / self.sim.policy_dt)
            if periods > MAX_CATCH_UP:
                self._clock, periods = (now, self.sim.time), 1
            for _ in range(periods):
                self._advance()
        time.sleep(0.001)  # 与父类相同：让出 GIL，避免空转占满 CPU

    @messages.handler
    def _on_policy_reset(self, _: messages.ResetEvent) -> None:
        # Studio 先把 data 重置到 MJCF 的 qpos0（Priority.CRITICAL），这里再放到复位姿态。
        self._restart()


class CommandPanel(plugin.ViewerPlugin):
    """界面线程：命令按键和 "Policy command" 面板。Studio 默认字体没有中文字形，面板文字用英文。"""

    # (按键, 是否按住 Shift, 命令分量, 增量)。左为正：侧向速度向左、转向逆时针都是正值。
    KEYS = ((imgui.Key.UpArrow, False, 0, KEY_STEP), (imgui.Key.DownArrow, False, 0, -KEY_STEP),
            (imgui.Key.LeftArrow, True, 1, KEY_STEP), (imgui.Key.RightArrow, True, 1, -KEY_STEP),
            (imgui.Key.LeftArrow, False, 2, KEY_STEP), (imgui.Key.RightArrow, False, 2, -KEY_STEP))

    def __init__(self, stepper: PolicyStepper) -> None:
        self.stepper, self.sliders = stepper, stepper.sliders

    @messages.handler
    def _on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        if not imgui.GetIO().WantCaptureKeyboard:
            def pressed(key, shift: bool = True) -> bool:
                # 修饰键须完全匹配：按住 Shift 时不会触发不带 Shift 的组合。
                return imgui.IsKeyChordPressed(int(key) | (int(imgui.Key.Shift) if shift else 0))
            for key, shift, index, delta in self.KEYS:
                if index < len(self.sliders.items) and pressed(key, shift):
                    self.sliders.set(index, self.sliders.values[index] + delta)
            if pressed(imgui.Key.X):
                self.sliders.values = np.zeros_like(self.sliders.values)
            if pressed(imgui.Key.R):
                self.stepper.reset_requested = True
        self.submit_hosted_gui("Policy command###policy_command", self._build_panel,
                               shape_hint=plugin.GuiShapeHint.TALL)

    def _build_panel(self) -> None:
        st, sim, sliders = self.stepper, self.stepper.sim, self.sliders
        values = sliders.values
        for index, (name, part, lo, hi) in enumerate(sliders.items):
            changed, value = imgui.SliderFloat(f"{part}##{name}", values[index], lo, hi, "%.2f")
            if changed:
                sliders.set(index, value)
        if imgui.Button("Zero (Shift+X)"):
            sliders.values = np.zeros_like(values)
        imgui.SameLine()
        if imgui.Button("Reset (Shift+R)"):
            st.reset_requested = True
        imgui.Separator()
        s = sim.state()
        imgui.Text(f"{'FALLEN - resetting' if st.fell_at is not None else 'running'}"
                   f"   t = {sim.time:.1f} s   falls = {st.falls}")
        imgui.Text(f"base vel  x {s.lin_vel_b[0]:+.2f}  y {s.lin_vel_b[1]:+.2f} m/s   yaw {s.ang_vel_b[2]:+.2f} rad/s")
        imgui.Text(f"root height {s.root_height:.2f} m   tilt {np.degrees(s.tilt):.1f} deg")
        imgui.Separator()
        imgui.TextWrapped("Keys (click the 3D view first): Up/Down, Shift+Left/Right, Left/Right change the first "
                          "three command values; Shift+X zero, Shift+R or Backspace reset, Space pause, "
                          "[ ] cameras, Esc free camera.")


def main() -> None:
    args = parse_args()
    try:
        pipeline, config = resolve_inputs(args.export, args.config, args.mjcf)
    except FileNotFoundError as e:
        raise SystemExit(f"错误：{e}") from None
    model = compile_with_tracking_camera(config.mjcf)
    sim = Deployment(config, pipeline, args.physics_dt, args.armature, model=model)
    stepper = PolicyStepper(sim, CommandSliders(sim))
    checkpoint = config.source.get("checkpoint")
    title = f"sim2sim: {sim.policy_name}" + (f" ({checkpoint})" if checkpoint else "")
    viewer_config = viewer_protocol.ViewerConfig(title=title, gfx="web",
                                                 http_port=args.port, private=args.private)
    print(f"[studio_play] MuJoCo {mujoco.__version__}，浏览器打开 http://<服务器地址>:{args.port}")
    # 不用 studio_app.SIM_PLUGINS（默认 StepControl + SimHistory）：前者由 PolicyStepper 替换，后者见模块说明。
    launch_passive.run(viewer_config, model=sim.model, data=sim.data,
                       plugins=[studio_app.App(), stepper, CommandPanel(stepper)])


if __name__ == "__main__":
    main()
