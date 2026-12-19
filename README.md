# robot_ws

在 GTX 1080 Ti（Pascal）上用 Isaac Lab 3.0（Newton + MuJoCo-Warp 后端）训练 Unitree G1 行走策略，并在 MuJoCo 中做 sim2sim 验证。

| 目录 | 内容 |
| --- | --- |
| [IsaacLab/](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0) | Isaac Lab 官方仓库，以 git 子模块引入，固定在 `v3.0.0` |
| [docs/](docs/isaaclab3-pascal-setup.md) | 在 1080 Ti 上搭建 Isaac Lab 3.0 环境 |
| [projects/](projects/README.md) | 独立开发工程：G1 训练（g1_locomotion）和 sim2sim |

## 获取代码

```bash
git clone --recursive https://github.com/Hongyuan-Liu/robot_ws.git
```

已经克隆但没带子模块时，在仓库根目录执行 `git submodule update --init`。

各工程通过相对路径 `../../IsaacLab` 使用 Isaac Lab 源码，在工程目录里执行 `uv sync` 即可创建环境，详见各工程的 README。用 Isaac Lab 自带的 `./isaaclab.sh -i` 安装时，需要先按[环境搭建文档](docs/isaaclab3-pascal-setup.md)给 Isaac Lab 打一处本地补丁。
