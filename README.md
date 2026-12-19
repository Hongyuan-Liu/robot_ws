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

## 许可证

本仓库自己的代码和文档采用 [MIT 许可证](LICENSE)。以下第三方内容不在此列，沿用各自的许可：

- `IsaacLab/` 子模块：Isaac Lab 官方仓库，BSD-3-Clause。
- `projects/g1_locomotion/.pre-commit-config.yaml`：来自 Isaac Lab 工程模板，BSD-3-Clause。
- `projects/sim2sim/robots/g1_29dof/` 中 Unitree 的 MJCF 和网格：BSD-3-Clause，见 [LICENSE.unitree](projects/sim2sim/robots/g1_29dof/LICENSE.unitree)。由 USD 转换得到的 `*_from_usd*` 文件同样来自 Unitree 的模型数据。
- `projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/` 中的 G1 USD 模型：来自 Unitree 的模型库，原库未附独立许可文件，见该目录的[来源说明](projects/g1_locomotion/src/g1_locomotion/assets/data/g1_29dof/来源说明.md)。
