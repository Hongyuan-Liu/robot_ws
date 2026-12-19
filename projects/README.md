# 独立开发工程

- [G1 Locomotion](g1_locomotion/README.md)：G1 29DOF 平地速度跟踪，采用 Isaac Lab 3.0 官方 External、Manager-based 和 RSL-RL 入口；包含训练、续训、Viser 回放及官方策略网络导出。移植自 isaaclab_ws v1.0，物理后端从 PhysX（Isaac Sim）改为 Newton + MuJoCo-Warp，以适配本机 GTX 1080 Ti。
- [G1 Mimic](g1_mimic/README.md)：G1 29DOF 动作跟踪（BeyondMimic），深蓝学院实践 9 的 Isaac Lab 3.0 实现；包含两个作业函数、动作文件生成、训练和 Viser 回放。
- [sim2sim](sim2sim/README.md)：把 LEAPP 导出的策略放到 MuJoCo 中验证；包含批量评估、Studio 浏览器交互演示和 USD 转 MJCF 工具。

和 v1.0 一样，每个工程有自己的 uv 环境（`.venv`）：在工程目录里执行 `uv sync` 即可创建。依赖通过相对路径 `../../IsaacLab` 指向 Isaac Lab 源码。
