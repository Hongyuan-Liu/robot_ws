# G1 Mimic

宇树 G1 29 自由度动作跟踪（BeyondMimic）。基于 Isaac Lab v3.0.0（kit-less）、**Newton + MuJoCo-Warp** 物理和 RSL-RL PPO，采用 Manager-based 工作流，任务设置与上游 [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) 一致。用于深蓝学院实践 9：实现 `_adaptive_sampling` 和 `_update_command`，再训练策略跟踪 `dance1_subject2` 舞蹈动作。

课程原本给了 mjlab 和 Isaac Lab 2.x 两条路线。本工程完全用 Isaac Lab 3.0 官方组件重写，不依赖旧版本。可以在 GTX 1080 Ti（Pascal）上训练。

## 文档

| 文档 | 内容 |
| --- | --- |
| [实现过程](docs/实现过程.md) | BeyondMimic 原理、两个函数逐步讲解、2.x → 3.0 的改动、数据流程、训练曲线解读、遇到的问题 |
| [作业一函数讲解](docs/作业一函数讲解.md) | `_adaptive_sampling`、`_update_command` 逐行讲解：形状、小例子、常见问题 |
| 作业指南（`docs/lessons/6/实践9_作业指南.md`，仓库根目录下） | 按步骤完成作业：准备、作业一测试、动作生成、训练、提交清单 |

## 安装

前提：`robot_ws/IsaacLab/` 已检出 v3.0.0。

```bash
cd robot_ws/projects/g1_mimic
uv sync
source .venv/bin/activate
isaaclab list_envs | grep G1Mimic
pytest                    # 不需要 GPU 的检查；加 -m gpu 运行 GPU 检查
```

Pascal 显卡的兼容设置在导入 `g1_mimic` 时自动应用（[warp_compat.py](src/g1_mimic/warp_compat.py)），不需要手动配置。

## 常用命令

脚本都在 [scripts/](scripts)，内部直接使用工程的 `.venv`，可以在任意目录运行；末尾追加的官方参数会覆盖默认值。以下在工程目录下执行：

```bash
scripts/motion_from_course_npz.sh ../../docs/lessons/6/实践9/dance1_subject2.npz motions/dance1_subject2.csv  # 课程 npz → csv
scripts/csv_to_npz.sh -f motions/dance1_subject2.csv --input_fps 50  # csv → 训练用 npz（仿真重放）
scripts/train.sh                     # 单卡训练：4096 个环境、20000 轮
scripts/train_multigpu.sh            # 3 卡训练（GPU 0,1,2）：每卡 4096 个环境、6700 轮
scripts/play.sh                      # 演示最新检查点，Viser 浏览器查看（默认端口 8080）
scripts/evaluate.sh                  # 完整播放评估：32 个机器人从第 0 帧播完整段动作，统计跳完的个数
```

续训：`scripts/train_multigpu.sh --checkpoint latest --max_iterations 3000 --run_name continued`。长时间训练放在 tmux 会话里运行。

## 代码结构

```text
src/g1_mimic/
├── warp_compat.py                 # Pascal 兼容设置，导入包时自动生效
├── evaluation.py                  # 完整播放评估（官方 play 的 --external_callback 回调）
├── assets/g1.py                   # G1 机器人配置、电机参数、动作缩放
├── motion/
│   ├── course_npz.py              # 课程 npz → csv
│   ├── csv_motion.py              # 读 csv、重采样到 50 Hz、求速度
│   └── replay.py                  # 在仿真里逐帧重放，记录各刚体位姿与速度，生成训练用 npz
└── tasks/tracking/
    ├── env_cfg.py                 # 场景、命令、观测、奖励、终止、随机化
    ├── physics_cfg.py             # Newton / MuJoCo-Warp 求解器参数
    ├── agents/rsl_rl_ppo_cfg.py   # PPO 参数
    └── mdp/                       # commands.py（含两个作业函数）、观测、奖励、终止、事件
```

## 输出目录

```text
motions/dance1_subject2.{csv,npz}         # 生成的动作文件（不入库）
logs/rsl_rl/g1_mimic/<时间戳>[_run_name]/  # 检查点 model_N.pt、TensorBoard 日志、配置快照
submission/                               # 作业提交材料（不入库）
```
