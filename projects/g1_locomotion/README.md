# G1 Locomotion

宇树 G1 29 自由度平地速度跟踪。基于 Isaac Lab v3.0.0（kit-less）、**Newton + MuJoCo-Warp** 物理和 RSL-RL PPO，采用 Manager-based 工作流，训练行为以宇树官方 `unitree_rl_lab` 为基准。

移植自 [isaaclab_ws v1.0](https://gitee.com/lhy-2026-code/isaaclab_ws/tree/v1.0/projects/g1_locomotion)：原版用 Isaac Sim 的 PhysX，本机 GTX 1080 Ti（Pascal）跑不了 Isaac Sim，所以改用 Newton 后端。移植时奖励、观测、动作、命令、终止、课程和 PPO 配置都没改；之后根据训练中发现的问题改了四处任务设置（转向范围、转向奖励权重、站立环境比例、线速度跟踪的 std），见[任务设计与宇树对照](docs/任务设计与宇树对照.md#2-与宇树不同的任务设置)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [使用说明](docs/使用说明.md) | 训练、续训、多卡、演示、评估、导出（含导出文件说明）、部署回放、查看器、录视频 |
| [训练结果](docs/训练结果.md) | 各次训练一览、每次的配置和评估数据，以及物理参数实测、与 PhysX 的对照 |
| [训练问题记录](docs/训练问题记录.md) | 训练和评估中遇到的问题：现象、分析、解决方法和改进结果 |
| [工程职责与运行](docs/工程职责与运行.md) | 代码组织：各配置文件的职责，训练入口如何把它们串起来 |
| [任务设计与宇树对照](docs/任务设计与宇树对照.md) | 观测、奖励、课程等任务细节与宇树实现的对照，以及与宇树不同的四处任务设置 |
| [移植修改记录](docs/移植修改记录.md) | 相对 v1.0 改了什么、为什么改，以及已知限制 |
| [sim2sim](../sim2sim/README.md) | 在 CPU 版 MuJoCo 4.2 中运行导出的策略（独立工程，各项目共用） |

## 安装

前提：`robot_ws/IsaacLab/` 已检出 v3.0.0。

```bash
cd robot_ws/projects/g1_locomotion
uv sync                               # 创建本工程的 .venv，首次约 3 分钟
source .venv/bin/activate
isaaclab list_envs | grep G1Locomotion
pytest                                # 13 个检查，改配置或升级 Isaac Lab 后自查
```

Pascal 显卡的兼容设置在导入 `g1_locomotion` 时自动应用（[warp_compat.py](src/g1_locomotion/warp_compat.py)），不需要手动配置。

## 常用命令

脚本都在 [scripts/](scripts)，内部直接使用工程的 `.venv`（不激活也能运行），可以在任意目录运行；末尾追加的官方参数会覆盖默认值。以下在工程目录下执行：

```bash
scripts/train.sh                                 # 单卡训练：4096 个环境、50000 轮
scripts/train_multigpu.sh --max_iterations 15000 # 3 卡训练（GPU 0,1,2）
scripts/play.sh                                  # 演示最新检查点（PyTorch），Viser 浏览器查看
scripts/evaluate.sh --eval_command 0.5 0 0       # 定量评估最新检查点
scripts/evaluate_robust.sh                       # 鲁棒性评估：9 个命令 + 命令切换，带推扰和噪声
scripts/export.sh                                # 把最新检查点导出为部署包，供 sim2sim / 实机
scripts/deploy.sh                                # 部署回放：在 Isaac Lab 里运行导出的部署包
```

指定检查点用 `--checkpoint <绝对路径>/model_N.pt`，短跑检查流程、固定速度命令、录视频等更多用法见[使用说明](docs/使用说明.md)。长时间训练建议在 tmux 会话里运行，见[长时间训练](docs/使用说明.md#长时间训练)。

## 输出目录

```text
logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/
├── model_N.pt                      # 训练检查点
├── params/、run.json               # 配置快照和运行元数据，续训和查找检查点要用
├── events.out.tfevents.*           # TensorBoard 日志
├── exported/                       # play 自动导出的网络（policy.pt、policy.onnx），只有网络，部署不用
├── eval/                           # evaluate.sh 的结果 JSON
├── G1Locomotion-Velocity-Flat-G1/  # export.sh 导出的部署策略和 deploy_config.yaml，sim2sim 使用
└── videos/{train,play}/            # 录制的 MP4
```

## 当前状态

当前模型是 `2026-12-25_08-56-40/model_14998`（转向修正 + 站立环境 10% + `track_linear` std 0.25，3 卡共 15000 轮）：前进、后退、侧移、0.5 rad/s 以上的原地转向（+0.5 处在边界上）和边走边转都能跟踪命令，后退、侧移的速度准确，零命令时静止站立，评估中没有倒地；0.4 rad/s 及以下的慢速原地转向不会（走路时的小转向正常）。sim2sim 到 MuJoCo 4.2 后所有命令都不倒地，误差与训练环境基本一致。各次训练遇到的问题和处理见[训练问题记录](docs/训练问题记录.md)，详见[训练结果](docs/训练结果.md)。

续训已在 3 卡上验证（2026-12-25），用法见[使用说明](docs/使用说明.md#续训)。
