# sim2sim：CPU 版 MuJoCo 4.x

把 Isaac Lab 里训练好的运控策略拿到 **CPU 版 MuJoCo 4.2** 中运行，检验它换了仿真器和机器人模型后是否还能用。这是 `projects/` 下各训练工程共用的部署验证工具，本身不训练。

这个目录相当于一份最小部署程序，不导入 Isaac Lab。策略用 Isaac Lab 官方的 LEAPP 导出：观测处理和动作处理都在 ONNX 里，部署端只需喂原始状态、执行 PD，以后上实机也是这套逻辑。部署包由官方 LEAPP 运行时 `InferenceManager` 运行（处理回接输入和初始值），本工具只补官方没有的 MuJoCo 一侧：按导出说明从 MuJoCo 读状态、显式 PD、复位与倒地判定、评估和浏览器交互。

Isaac Lab 自带的 `isaaclab leapp deploy` 做的是同一件事，只是在 Isaac Lab 自己的仿真和 USD 模型里运行；G1 工程用 `scripts/deploy.sh` 调用它（见 G1 使用说明的[部署回放](../g1_locomotion/docs/使用说明.md#部署回放)）。sim2sim 结果异常时，先用它跑同一个导出，可以区分问题出在导出还是 MuJoCo 一侧。

## 目录

```
sim2sim/
├── scripts/
│   ├── eval_velocity.sh  速度跟踪任务的固定命令批量评估
│   ├── studio.sh         MuJoCo Studio 浏览器交互
│   └── usd2mjcf.sh       把机器人 USD 转成 MJCF（可选工具）
├── src/sim2sim/
│   ├── core.py           通用核心：用官方 InferenceManager 运行部署包，按导出说明从 MuJoCo 读状态，显式 PD，复位与倒地判定
│   ├── eval_velocity.py  批量评估的实现
│   ├── studio_play.py    浏览器交互的实现，命令滑块按策略输入自动生成
│   └── usd2mjcf.py       USD → MJCF 转换的实现，在独立环境中运行
├── robots/               MJCF 和网格，每个机器人一个目录，来源写在目录里的来源说明.md
├── pyproject.toml
└── uv.lock
```

`core.py` 与机器人、任务无关；`eval_velocity.py` 只适用于速度跟踪类任务；`studio_play.py` 适用于任何有命令输入的任务。

每次运行需要三样东西，sim2sim 本身不存放任何训练相关的配置：

| 输入 | 来源 |
| --- | --- |
| 策略（ONNX + 说明其输入输出的 YAML） | 训练工程 `scripts/export.sh` 的 LEAPP 导出 |
| 部署配置 `deploy_config.yaml`：复位姿态、转子惯量、力矩上限、倒地判定、回合时长、命令范围 | 同一次导出时从训练配置自动生成，与 ONNX 在同一目录 |
| 机器人模型 MJCF | 默认在本目录 `robots/` 下找与部署配置中模型名（训练用的 USD 文件名）同名的 `.xml`；也可以用 `--mjcf` 指定 |

现有机器人：G1 29 自由度（`robots/g1_29dof/`），对应 [projects/g1_locomotion](../g1_locomotion/README.md)。

## 安装

本目录有独立的 uv 环境。训练环境被 Isaac Lab 3.0 和 Newton 1.6 锁在 `mujoco~=3.12`，所以两边要分开。

```bash
cd projects/sim2sim
uv sync    # 创建本工具的 .venv：mujoco 4.2.0、leapp（官方运行时，从 NVIDIA 源安装）、CPU 版 torch、imageio[ffmpeg] 等，约 1.4 GB
```

## 用法

**1. 在训练项目中导出策略**（每个检查点做一次）。以 G1 为例，在 `projects/g1_locomotion` 下执行：

```bash
scripts/export.sh                                       # 最新一次训练的最新检查点，约 1 分钟
scripts/export.sh --checkpoint <绝对路径>/model_N.pt    # 指定检查点
```

导出到检查点所在运行目录下的 `<任务名>/`，即下一步用的导出目录。每个文件的含义见 G1 使用说明的[导出的文件](../g1_locomotion/docs/使用说明.md#导出的文件)。

**2. 在 MuJoCo 4.2 中运行**（在 `projects/sim2sim` 下执行）。第一个参数是第 1 步生成的**导出目录**，即 `<运行目录>/<任务名>/`，ONNX、YAML 和 `deploy_config.yaml` 都在里面，自成一个部署包。也可以直接给其中的 YAML，与官方 `isaaclab leapp deploy --pipeline` 的习惯相同：

```bash
scripts/eval_velocity.sh <导出目录> --command 0.5 0 0                              # 指标打印到终端
scripts/eval_velocity.sh <导出目录> --command 1.0 0 0 --output r.json --csv r.csv  # 另存 JSON 和逐步 CSV
SOFTWARE_GL=1 scripts/eval_velocity.sh <导出目录> --duration 10 --video walk.mp4   # 录视频
scripts/studio.sh <导出目录>                                                       # 浏览器交互，见下文
```

G1 当前的导出目录是 `../g1_locomotion/logs/rsl_rl/g1_velocity/2026-12-25_08-56-40/G1Locomotion-Velocity-Flat-G1`。

脚本内部直接使用本工具的 `.venv`，不需要激活环境，在任意目录下都能运行。

`eval_velocity.sh` 的参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `<导出目录>` | 必填 | `scripts/export.sh` 生成的导出目录，或其中的 YAML |
| `--config` | 导出目录里的 `deploy_config.yaml` | 部署配置，一般不用指定 |
| `--mjcf` | `robots/` 下与模型名同名的 `.xml` | 机器人 MJCF，例如换用从 USD 转换的版本（`studio.sh` 也支持） |
| `--command VX VY WZ` | `0.5 0 0` | 固定速度命令：前后 m/s、侧向 m/s、转向 rad/s |
| `--command-name` | `base_velocity` | 速度命令在 LEAPP 中的名称，分量须为 `lin_vel_x`、`lin_vel_y`、`ang_vel_z` |
| `--duration` | 配置的回合时长 | 仿真时长 s |
| `--physics-dt` | 0.002 | 物理步长，须整除策略周期 |
| `--armature` | 配置值 | 覆盖转子惯量 kg·m²，例如 0 表示宇树原版 |
| `--output` / `--csv` | — | 指标 JSON（含部署配置里记录的检查点）；逐步记录机体速度、高度、倾角的 CSV |
| `--video` / `--video-size` | — / 640×360 | 离屏录制 MP4，相机跟随根连杆 |

- 不录视频时，G1 的 20 s 仿真约 1.4 s 跑完，约为实时的 14 倍；启动（导入 torch 等）另需约 4 s。
- 本机显卡驱动没有 NVIDIA 的 OpenGL 库，录像要加 `SOFTWARE_GL=1`，用 Mesa CPU 软件渲染。640×360 录 10 s 约 1 分钟。
- 指标的定义与 G1 项目的 `scripts/evaluate.sh`（Isaac Lab 中的评估）相同：在每个策略步之前采样，取整回合的平均值。

## 接入新的机器人或任务

1. **机器人**：把 MJCF 和网格放到 `robots/<机器人>/`，并写一份 `来源说明.md`。MJCF 可以来自厂商或其他仓库，也可以用 `usd2mjcf.sh` 从训练用的 USD 转换（见下一节）。与训练用的 USD 同名的 MJCF 是默认模型，其他的用 `--mjcf` 指定。要求：
   - 第一个关节是根连杆的自由关节，工具据此确定根连杆；
   - 策略控制的每个关节有一个同名关节上的 `<motor>`；力矩上限优先取部署配置，其次是关节的 `actuatorfrcrange`。
2. **部署配置**：在训练工程中让导出脚本生成 `deploy_config.yaml`。G1 的做法见 [g1_locomotion 的 deploy_config.py](../g1_locomotion/src/g1_locomotion/deploy_config.py)：它从训练配置读出复位姿态、各关节转子惯量和力矩上限、终止条件（根部过低、倾斜过大）、回合时长和命令范围，对 Manager-based 任务基本通用，可以直接复制。
3. **策略输入**：`core.py` 按 LEAPP YAML 里每个输入的 `isaaclab_connection` 读取数据。目前支持：
   - `command:<名称>`：任意命令，分量名取自导出的 `element_names`；
   - `state:robot:<属性>`：`root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_lin_vel_b`、`root_ang_vel_w`、`root_ang_vel_b`、`projected_gravity_b`、`joint_pos`、`joint_vel`。

   遇到其他输入（例如高度扫描、脚底接触）会直接报错，提示要在 `Deployment._STATE_READERS` 中补一行读取方法。传感器类输入需要在 MuJoCo 中自己实现，例如用射线检测做高度扫描。
4. **策略输出**：目前支持关节位置目标加 kp/kd（`kind` 为 `target/joint/position`、`kp`、`kd`），这是 Isaac Lab 运控任务最常见的动作形式。
5. **评估指标**：速度跟踪任务直接用 `eval_velocity.sh`；其他任务（动作跟踪、跳跃等）在 `src/sim2sim/` 下各写一个评估模块，复用 `core.resolve_inputs` 和 `core.Deployment`，再在 `scripts/` 下加一个同样写法的入口脚本。`studio.sh` 不需要改。

## 从 USD 转换 MJCF

```bash
scripts/usd2mjcf.sh <机器人.usd> <输出.xml>   # 网格写到输出目录的 meshes/ 下
```

厂商的 MJCF 和训练用的 USD 往往是分别制作的，两者的质量、惯量、碰撞形状等不一定一致。这个工具用 Newton 读取 USD 再写出 MJCF，与 Isaac Lab 3.0 训练时 USD 进入 MuJoCo-Warp 的路径相同，所以转出的模型与训练一致。转换后做三处整理：名称改回 USD 中的原名，执行器换成每个关节一个力矩电机，加上地面和灯光。

- 只转换 USD 里的内容。训练配置在 Python 里覆盖的转子惯量、力矩上限、PD 增益、初始姿态不在 USD 里，由部署配置提供。
- Newton 依赖 MuJoCo 3.x，与本工具的 MuJoCo 4.x 冲突，所以脚本用 `uv run --script` 在独立的缓存环境中运行，依赖写在 `usd2mjcf.py` 的文件头。第一次运行需要下载约 200 MB；之后转换 G1 约 20 s，只用 CPU。
- 官方只有 MJCF → USD 的转换器（[mujoco-usd-converter](https://github.com/newton-physics/mujoco-usd-converter)），没有反方向的。社区的 [fiveages-sim/usd2mjcf](https://github.com/fiveages-sim/usd2mjcf) 也基于 Newton，功能更全，但较新，依赖的 Newton 和 MuJoCo 版本与训练不同。

## 浏览器实时查看与键盘控制（MuJoCo Studio）

MuJoCo 4.x 自带 Studio Web Viewer：仿真在服务器 CPU 上运行，界面和画面推到浏览器，服务器不需要显示器或 GPU。界面就是 MuJoCo 原生的 Studio。

```bash
scripts/studio.sh <导出目录>   # 默认端口 8090，局域网可访问；--private 只允许本机
```

在浏览器打开 **http://<服务器地址>:8090**。

- **相机**：默认是跟随根连杆的 "track" 相机。
- **Policy command 面板**：在右侧。每个命令分量一个滑块（G1 速度任务为 `lin_vel_x`、`lin_vel_y`、`ang_vel_z`），范围取部署配置（即训练演示模式的命令范围）；另有清零/重置按钮，以及机体速度、根部高度、倾角、倒地次数。
- **命令为什么用方向键**：Studio 已经把大部分单个字母键用作显示开关（自由相机下 WASD 还用来移动相机），方向键原本只用于历史回放，这里没有接入回放，正好空出来。按键前先点一下三维画面。

| 按键 | 作用 |
| --- | --- |
| ↑ / ↓ | 第 1 个命令分量 ±0.1（G1：前后速度） |
| Shift+← / Shift+→ | 第 2 个命令分量 ±0.1（G1：侧向速度，← 为向左） |
| ← / → | 第 3 个命令分量 ±0.1（G1：转向，← 为左转；训练范围 ±1.0；当前模型原地转向要按到 0.5 才会转，见下文） |
| Shift+X | 命令清零 |
| Shift+R 或 Backspace | 重置机器人 |
| Space | 暂停 / 继续（Studio 自带；暂停时单步推进一个策略周期） |
| `[` / `]`，Esc | 切换相机，回到自由相机 |

- **实现方式**：继承 Studio 默认的 `StepControl` 插件，把"调用 `mj_step`"换成 `Deployment.step`（策略 + 若干显式 PD 物理步），所以暂停、倍速、重置照常可用，控制流程与批量评估完全相同。
- **不能改用 `mjcb_control` 的原因**：`mjcb_control` 是进程级的全局回调，Studio 在界面线程里编译自己的模型时也会触发它并报错。
- **已知的显示问题**：倍速旁的实测值固定显示 "-1%"。Studio 只统计它自己 C++ 步进器的速度，不影响运行。
- **没有接入 Studio 的历史回放（原生用 ←/→ 逐帧回看）**：它只回放物理状态，不回放策略的回接输入，回放后继续运行会不一致。
- **已验证**：用无头 Chromium 打开页面，机器人和面板显示正常；按 3 次 ↑、1 次 Shift+←、1 次 ←、2 次 → 后命令变为 [0.3, 0.1, -0.1]，实际速度约 0.25 / 0.08 m/s，运行 58 s 没有倒地。

## G1 速度任务的结果

检查点：`2026-12-25_08-56-40/model_14998`（转向修正 + 站立环境 10% + `track_linear` std 0.25，见 G1 项目的[训练结果](../g1_locomotion/docs/训练结果.md)）。和训练的差别（sim2sim 要检验的内容）：

| 项 | 训练 | sim2sim |
| --- | --- | --- |
| 物理引擎 | MuJoCo-Warp 3.12（GPU，float32），碰撞检测用 Newton | MuJoCo 4.2（CPU，float64），用 MuJoCo 自带的碰撞检测 |
| 机器人模型 | USD（`g1_29dof_rev_1_0.usd`） | 宇树原版 MJCF（`robots/g1_29dof/`，同一型号，宇树另行制作）；或从 USD 转换的 MJCF |
| 执行器 | 隐式 PD，由物理引擎求解 | 显式 PD，部署代码在每个物理步计算力矩 |
| 力矩上限 | 训练配置：踝关节、腰部 roll/pitch 为 25 N·m | 按部署配置补为训练值；宇树 MJCF 和 USD 本身都写的是 50 N·m |
| 转子惯量 armature | 每关节 0.01 | MJCF 未设置（0）；按部署配置补为训练值 0.01，`--armature 0` 改回 0，见下文 |
| 脚底碰撞 | USD：每只脚 5 个半径 5 mm 的小球 + 1 个盒子 | 宇树 MJCF：每只脚 4 个小球；从 USD 转换的与训练相同 |
| 物理步长 | 0.005 s（分 2 个子步） | 0.002 s，策略周期仍为 0.02 s |
| 积分器 | implicitfast | 宇树 MJCF：Euler；转换的：implicitfast。两者只在有速度相关力（如关节阻尼）时不同，这里没有 |
| 运行方式 | 训练框架，4096 个环境并行 | 单个机器人，独立脚本，ONNX 在 CPU 上推理 |

两边都属于 MuJoCo 家族，求解算法本质相同，所以这不是换物理引擎的强检验。它主要检验三件事：模型文件的差异、碰撞检测的差异、部署代码是否正确。

两份模型逐项对比过（连杆质量、质心、惯量、关节轴、限位）：除上表列出的几项外完全一致，总质量都是 33.341 kg。

每个命令跑一个 20 s 回合，不加噪声、随机化和推扰。Isaac Lab 一列是 G1 项目 `scripts/evaluate.sh` 的结果（16 个环境 × 2 回合）。两边的线速度都取根连杆质心的速度。

| 命令 (vx, vy, wz) | 线速度误差：Isaac Lab | 线速度误差：宇树 MJCF | 线速度误差：USD 转换 | 转向误差：Isaac Lab | 转向误差：宇树 MJCF | 转向误差：USD 转换 |
| --- | --- | --- | --- | --- | --- | --- |
| (0.5, 0, 0) | 0.028 | 0.030 | 0.032 | 0.047 | 0.036 | 0.038 |
| (1.0, 0, 0) | 0.055 | 0.055 | 0.059 | 0.074 | 0.073 | 0.073 |
| (-0.5, 0, 0) | 0.041 | 0.052 | 0.053 | 0.056 | 0.058 | 0.058 |
| (0, 0.3, 0) | 0.027 | 0.035 | 0.035 | 0.057 | 0.046 | 0.046 |
| (0, 0, 0) | 0.001 | 0.003 | 0.003 | 0.004 | 0.016 | 0.016 |
| (0, 0, 0.1) | 0.001 | 0.002 | 0.002 | 0.097 | 0.091 | 0.091 |
| (0, 0, 0.2) | 0.002 | 0.007 | 0.007 | 0.191 | 0.165 | 0.165 |
| (0, 0, 0.4) | 0.018 | 0.031 | 0.027 | 0.326 | 0.229 | 0.270 |
| (0, 0, 0.5) | 0.034 | 0.036 | 0.036 | 0.271 | 0.096 | 0.096 |
| (0, 0, 1.0) | 0.039 | 0.046 | 0.046 | 0.180 | 0.174 | 0.174 |
| (0, 0, -0.5) | 0.031 | 0.035 | 0.035 | 0.088 | 0.108 | 0.108 |
| (0.5, 0, 0.5) | 0.031 | 0.039 | 0.043 | 0.113 | 0.091 | 0.094 |
| (0.5, 0, 0.2) | 0.029 | 0.033 | 0.036 | 0.067 | 0.043 | 0.045 |

结论：

- 策略迁移到 MuJoCo 4.2 后，两份模型上所有命令都撑满 20 s，误差和训练环境基本一致。
- 原地转向（0.5 rad/s 起）和边走边转在 MuJoCo 中同样能跟踪；0.4 rad/s 及以下的慢速原地转向在两边都不转或只转一部分，与训练环境一致，是策略本身的限制。+0.5 rad/s 处在死区边界上：Isaac Lab 里只转一半，MuJoCo 里能转到位。
- 两份模型的结果几乎相同，差别最大的是处在死区边界上的原地转 0.4 rad/s。
- 部署代码的关节对应、状态读取、PD 都已验证正确。
- 线速度要取**质心**速度才能和 Isaac Lab 对比：Isaac Lab 的 `root_lin_vel_*` 是质心速度，而 MuJoCo 自由关节的 `qvel[0:3]` 是骨盆原点的速度（G1 骨盆质心在原点下方 7.6 cm，前进 0.5 m/s 时两者平均差 0.019 m/s）。`core.py` 已按质心计算。
- 本节结果的文件保存在该运行目录下的 `sim2sim/` 中：`walk_0.5.mp4`（前进 0.5 m/s，10 s）、`turn_0.5.mp4`（原地转向 0.5 rad/s，10 s）、对应的 CSV、各命令的 JSON（宇树 MJCF），以及 `from_usd/` 下的 JSON（USD 转换）。
- 之前的模型的结果保存在各自运行目录的 `sim2sim/` 中：`2026-12-23_09-05-14`（`track_linear` std 0.5，后退、侧移偏慢，原地转向 0.4 rad/s 起能转）；转向修正前的 `2026-12-17_15-59-40_mgpu3_15k`（原地转向在两个仿真器里都没学会）。

**转子惯量的发现**：用 `--armature 0`（宇树原版）时，所有命令都在 0.6～2.5 s 内倒地。改小物理步长后可以稳定行走：

| 物理步长 | 结果 |
| --- | --- |
| 0.0005 s | 不倒，线速度误差 0.127 |
| 0.0002 s | 不倒，线速度误差 0.067 |

上表是旧模型 `mgpu3_15k` 的结果。当前模型复测结论相同：`--armature 0` 时 1.0～2.9 s 内倒地，物理步长 0.0005 s 时不倒，前进 0.5 m/s 的线速度误差 0.049。

这说明倒地是数值稳定性问题，不是策略的问题。腕部等小连杆的转动惯量很小，显式 PD 在 0.002 s 步长下会发散。真实电机经过减速器后，等效转子惯量不为 0，所以部署配置沿用训练值 0.01 更符合实际。

## 关于 MuJoCo 4.x

宇树为 3.x 写的 MJCF 不用修改，可以直接加载。版本变化见 [MuJoCo changelog](https://mujoco.readthedocs.io/en/latest/changelog.html)。
