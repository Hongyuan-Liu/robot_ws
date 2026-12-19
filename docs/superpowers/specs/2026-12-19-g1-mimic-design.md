# G1 动作跟踪（实践9 BeyondMimic）Isaac Lab 3.0 实现：设计

日期：2026-12-19

## 1. 意图

在本机（3 × GTX 1080 Ti，sm_61，无 Isaac Sim）完成深蓝学院《人形机器人运动控制》实践9：实现 BeyondMimic 轨迹命令的两个核心函数，训练 Unitree G1 跟踪舞蹈动作 `dance1_subject2`，交出作业。

用户的要求：

- **完全基于 Isaac Lab 3.0**，运行时不依赖 unitree_rl_lab、Isaac Lab 2.x 或 Isaac Sim，便于后续在此基础上继续做别的动作。
- **简洁优雅，不重复造轮子**：Isaac Lab 3.0 官方已有的组件优先使用，只自己写官方没有的部分。
- 两个核心函数由 Claude 实现，代码要有足以学习的注释（用户需要能解释实现逻辑、张量维度和修改原因）。
- 实现完成后，重写一份**针对 3.0 的作业指南**；另写一份**实现过程文档**，记录流程和细节，供用户学习。
- 最后按作业要求准备好提交材料并打包成 zip。

## 2. 目标、非目标、反目标

**目标**

1. 新工程 `projects/g1_mimic`：G1 单一动作跟踪任务，用官方 `isaaclab train / play / train_multigpu` 训练和回放。
2. 课程测试 `bymic_commands_isaaclab_test.py` 对提交文件全部通过。
3. 训练达到 5.6 的验收标准。
4. 两份文档 + 打包好的 `用户名-实践9.zip`。

**非目标**

- 真机部署、LEAPP 导出、sim2sim 验证（以后需要再做）。
- 多段动作、动作库。
- MJLAB 路线。

**反目标**（做出来也算失败）

- 运行时 import unitree_rl_lab 或依赖 Isaac Sim / PhysX 接口。
- 把官方已有的奖励、事件、数学工具再抄一份。
- 课程材料（压缩包、原版说明、TODO/测试文件、由课程动作生成的 npz/csv）进入公开 git 仓库。
- 修改 `IsaacLab/` 子模块。
- 提交的 `P1_commands_todo.py` 与实际训练所用的函数实现不一致。

## 3. 约束

- **硬件**：沿用 g1_locomotion 已验证的 Pascal 方案：cu126 torch、cu12 warp、`warp_compat` 关闭 MathDx 和反向核、多卡 `NCCL_P2P_DISABLE=1`；Newton 碰撞检测（`use_mujoco_contacts=False`）。
- **Isaac Lab 3.0 与课程文件的差异**：
  - 四元数顺序：3.0 是 xyzw；课程文件、课程 npz 和课程测试都是 wxyz。
  - 读取仿真数据：`robot.data.*` 返回 ProxyArray，要用 `.torch` 取张量。
  - 写入状态：用 `write_root_pose_to_sim_index` 等 `_index` 接口。
  - 关节、刚体顺序：Newton 为深度优先（与 MJCF 相同），PhysX 为广度优先。
- **课程材料**：只有 `dance1_subject2.npz`，没有 csv。这个 npz 是 50 fps、6574 帧、29 关节、30 刚体，按 Isaac Lab 2.x（PhysX 广度优先）顺序，四元数 wxyz。
- **课程测试的写法**：测试用替身模块模拟 Isaac Lab 2.x 接口（张量形式的 `robot.data`、`write_root_state_to_sim`）。所以能通过测试的提交文件必须是课程的 2.x 版 TODO 文件，不能是 3.0 版的 `commands.py`。
- **Newton 摩擦**：Newton 接触摩擦取两者的较大值，忽略 `friction_combine_mode`。按 g1_locomotion 的做法，地面摩擦设 0，机器人摩擦做随机化，等效于官方的 multiply。
- **长任务**：在 tmux 里运行；正式训练开始前要征得用户同意；不能动 g1_locomotion 的 `logs/`。

## 4. 方案比较

| 方案 | 做法 | 取舍 |
| --- | --- | --- |
| **A. 独立的 3.0 原生工程（选用）** | 新建 `projects/g1_mimic`，按 3.0 接口重写 unitree_rl_lab mimic 任务的必要部分，官方已有的直接用 | 干净、可持续；工作量最大，约 600～800 行 |
| B. 在 unitree_rl_lab 上加兼容层 | 保留原仓库，用垫片把 2.x 接口映射到 3.0 | 仍依赖老版本，到处打补丁，违背"完全 3.0" |
| C. MJLAB 路线 | 用 unitree_rl_mjlab | MuJoCo-Warp 自带碰撞在 sm_61 上有编译失败的先例；当前版本与作业不符 |

用户选择两个函数由 Claude 实现（2026-12-19）。用户要求完全基于 3.0、优先使用官方组件，排除了 B；C 已在评估中排除。

## 5. 设计

### 5.1 工程结构

```
projects/g1_mimic/
├── pyproject.toml          # 与 g1_locomotion 相同的依赖和 Pascal 构建来源；入口点 isaaclab.tasks
├── README.md / LICENSE(MIT) / .gitignore
├── docs/实现过程.md         # 学习用的实现过程文档
├── scripts/                # 薄封装，调用官方 CLI，风格同 g1_locomotion（直接执行、无 bash 前缀）
│   ├── train.sh  train_multigpu.sh  play.sh  software_gl.sh
│   ├── motion_from_course_npz.sh   # 课程 npz → csv（只因课程没给 csv）
│   └── csv_to_npz.sh               # csv → 3.0 原生 npz（官方转换流程的 3.0 版本）
├── src/g1_mimic/
│   ├── __init__.py  warp_compat.py # warp_compat 与 g1_locomotion 相同
│   ├── assets/g1.py + data/g1_29dof/   # 同一份 unitree_model USD（git 中重复的内容只存一次）
│   ├── motion/                     # csv 读取与插值、npz 生成
│   └── tasks/tracking/
│       ├── __init__.py             # gym.register
│       ├── env_cfg.py              # 场景、观测、动作、奖励、终止、事件
│       ├── physics_cfg.py
│       ├── agents/rsl_rl_ppo_cfg.py
│       └── mdp/  commands.py observations.py rewards.py terminations.py events.py
├── tests/
└── motions/                # 生成的 csv/npz（gitignore）
```

课程材料解压到 `docs/lessons/实践9/`（已被 gitignore）；提交材料生成到 `projects/g1_mimic/submission/`（gitignore）。

### 5.2 优先使用的官方组件

- **环境与训练**：`ManagerBasedRLEnv`、`CommandTerm`、RSL-RL 配置类、`isaaclab train / play / train_multigpu`（含 `--video`）、Viser 查看器。
- **奖励**：`joint_acc_l2`、`joint_torques_l2`、`action_rate_l2`、`joint_pos_limits`、`undesired_contacts`。
- **观测**：`generated_commands`、`base_ang_vel`、`base_lin_vel`、`joint_pos_rel`、`joint_vel_rel`、`last_action`。
- **事件**：`randomize_rigid_body_material`、`randomize_rigid_body_com`、`push_by_setting_velocity`。
- **终止**：`time_out`。
- **工具**：数学工具（`quat_*`、`yaw_quat`、`subtract_frame_transforms`、`matrix_from_quat`、`quat_slerp`、`axis_angle_from_quat`、`sample_uniform`）、`VisualizationMarkers` / `FRAME_MARKER_CFG`（Viser 能显示）、`SimulationContext` + `InteractiveScene`（转换动作时回放用）。

### 5.3 自己写的部分

只写官方没有的：

- **`MotionCommand` / `MotionCommandCfg`**（3.0 版）：结构与课程 TODO 文件一致。
  - 加载 npz 时按 3.0 的约定读取（四元数 xyzw）。
  - 机器人数据经属性读取（内部用 `.torch`），重置写入用 `_index` 接口。
  - 单位四元数初始化在 w 分量，即 xyzw 的第 3 位。
  - **`_adaptive_sampling` 与 `_update_command` 的函数体与提交文件逐字相同**（见 5.7）。
- **观测**：`motion_anchor_pos_b`、`motion_anchor_ori_b`、`robot_body_pos_b`、`robot_body_ori_b`。
- **奖励**：6 个跟踪奖励（锚点位置/姿态、刚体相对位置/姿态、刚体线/角速度，均为 exp 形式）。
- **终止**：`bad_anchor_pos_z_only`、`bad_anchor_ori`、`bad_motion_body_pos_z_only`。
- **事件**：`randomize_joint_default_pos`。3.0 没有这个事件，写一个最小版本：同时改默认关节位置和动作偏移。若 3.0 不允许修改已初始化的默认值，就只改动作偏移，并记录原因。
- **机器人配置**：BeyondMimic 那套执行器参数。按转子惯量和 10 Hz、阻尼比 2 计算 PD 增益；动作缩放 0.25 × 力矩上限 / 刚度。初始姿态取 unitree mimic 配置。
- **任务参数**：沿用 unitree_rl_lab dance_102 的取值，包括 14 个跟踪刚体（锚点为 `torso_link`）、奖励权重和 std、终止阈值、推扰范围、PPO 超参数、30 s 回合、dt 0.005、decimation 4。

### 5.4 动作数据流程

```
课程 npz（2.x 顺序, wxyz） ──motion_from_course_npz──▶ csv（unitree 格式：根位置, 根四元数 xyzw, 29 关节按 SDK 顺序）
csv ──csv_to_npz（Isaac Lab 3.0 回放, Newton 正运动学）──▶ 3.0 原生 npz（Newton 顺序, xyzw）
```

- **csv 作为标准输入**：与官方流程一致，以后换别的动作（unitree 的 csv）直接走第二步。
- **课程 npz 的关节名顺序**：由 USD 运动学树按广度优先求出，并用正运动学交叉验证。用 3.0 回放这组关节角，得到的刚体位置应与课程 npz 一致（毫米级以内）。
- **验证不通过时**（实现者决定）：从课程 npz 只取根位姿和关节角写入 csv，刚体位姿和速度都在 3.0 中重新计算。所以正运动学校验只用来确认关节名顺序，模型本身不必与课程逐字相同。课程 npz 和本仓库 USD 都来自 unitree_model 的 `g1_29dof_rev_1_0`，刚体数同为 30。若误差超过毫米级，先检查关节顺序；确认顺序无误后，接受较大误差并在文档中记录数值，不另引入第二份 USD。
- **生成的 npz 额外存 `joint_names`、`body_names`**：加载时检查与机器人一致，顺序不对就报错，避免悄悄错位。
- **回放方式**：只写状态、不步进物理，靠 Newton 正运动学更新刚体位姿和速度。具体调用（`sim.forward()` 或等价接口）实现时确认。

### 5.5 物理、训练与验证

- **物理**：沿用 g1_locomotion 的 Newton/MJWarp 参数。舞蹈姿态和自碰撞可能需要更多约束和接触，`njmax` / `nconmax` 在冒烟测试中实测后再定。
- **质心随机化**：官方注明在 Newton 上可能不稳定。短训练中若出现 NaN 或爆炸就关闭，并记入文档。
- **验证分级**：
  1. 冒烟：32 个环境、10 轮，无报错；Viser 能看到机器人和目标标记，参考动作和机器人对得上。
  2. 短训：1 卡 × 4096 个环境、约 300 轮，回合长度和跟踪奖励上升。
  3. 正式训练：3 卡 × 4096 个环境、约 6700 轮（≈ 4096 × 20000 的样本量），预计 7～8 小时，在 tmux 中运行。**开始前征得用户同意。**
- **课程测试**：对 `P1_commands_todo.py` 运行课程测试，3 项全部通过。

### 5.6 训练验收（用户确认，2026-12-19）

作业本身没有量化门槛，评分只有两项定性描述："曲线符合预期（机器人有效学习，采样分布合理）"和"真实训练（机器人正确跟踪轨迹）"。下面的验收方式按这两项制定：

1. **有效学习**：`Train/mean_episode_length` 和 `Episode_Reward/motion_body_pos` 上升；`Metrics/motion/error_joint_pos` 和 `Policy/mean_std` 下降。
2. **采样分布合理**：`Metrics/motion/sampling_entropy` 不塌到接近 0，也就是不死盯一小段动作；`Metrics/motion/sampling_top1_bin` 指向较难的时间段并随训练变化，不一直卡在同一处。
3. **正确跟踪轨迹**：回放视频里机器人完整跳完舞、不摔倒。`Episode_Termination/time_out` 的比例只作参考，不作为硬性门槛。
4. **训练量**：按作业的 Env × Step = 4096 × 20000 换算，3 卡 × 4096 个环境约 6700 轮。

另有两条过程安排，作业没有要求，用来避免白跑 7～8 小时：

- **中途检查**：约 2000 轮时查看曲线和回放；明显不对（回合长度不涨、频繁摔倒）时停下，和用户商量。
- **结束时未达标**：先从最后一个检查点续训约 3000 轮；仍不行就停下分析，和用户商量调参，不自行反复重训。

### 5.7 提交文件与实际实现保持一致

- `P1_commands_todo.py` = 课程的 `bymic_commands_isaaclab_todo.py`，只填写两个函数，其余不动。
- 工程里的 `commands.py` 用同样的两个函数体，函数之外是 3.0 的接口适配。两个函数只用到版本无关的成员（`time_steps`、bin 统计、锚点属性、`_resample_command` 等）和四元数工具函数，所以能逐字相同。
- 加一个测试：若课程材料存在，用 AST 比较两边的函数体是否相同；不存在则跳过。

### 5.8 提交材料

| 文件 | 生成方式 |
| --- | --- |
| `P1_commands_todo.py` | 见 5.7 |
| `P1_commands_test_output.png` | 课程测试的真实终端输出，渲染成终端样式图片；用户若想自己截图也可以 |
| `P2_scalars_all.png` | 正式训练的 TensorBoard 页面截图（无头 Chromium），含 7 条曲线：`Train/mean_episode_length`、`Episode_Reward/motion_body_pos`、`Episode_Termination/time_out`、`Metrics/motion/sampling_entropy`、`Metrics/motion/sampling_top1_bin`、`Metrics/motion/error_joint_pos`、`Policy/mean_std`（已确认 3.0 + rsl-rl 5.5 记录的就是这些名字） |
| `P2_play.mp4` | 官方 `isaaclab play --video` 加软件渲染录制，不超过 30 s |
| `用户名-实践9.zip` | 打包；用户名到时询问用户 |

### 5.9 文档

- **`docs/lessons/实践9_作业指南.md`**：改写为 3.0 版作业指南。保留原版的关键要求（任务、函数要求、7 条曲线、提交和评分），操作步骤全部换成本工程的命令。
- **`projects/g1_mimic/docs/实现过程.md`**：学习用。内容包括：
  - BeyondMimic 原理概要；
  - 两个函数逐步讲解，含张量形状；
  - 从 2.x 到 3.0 的每处改动及原因；
  - 动作数据流程；
  - 训练过程和曲线解读；
  - 遇到的问题；
  - 提交材料是怎么生成的。
- 更新 `projects/README.md`，加入 g1_mimic。

## 6. 留给实现者决定

- 文件内部组织、函数拆分和命名。
- 冒烟测试中定下的 `njmax` / `nconmax`、`save_interval` 等数值。
- 课程测试输出图片的具体样式。
- 动作 npz 生成脚本的参数细节（帧范围、输出 fps 默认 50）。
