# 在 GTX 1080 Ti 上搭建 Isaac Lab 3.0 训练环境

Dec 15, 2026 @liuhongyuan

## 概述

Isaac Lab 3.0 可以在 GTX 1080 Ti（Pascal，sm\_61）上用 Newton / MuJoCo Warp 后端训练机器人，不需要 Isaac Sim。2026-12-15 在 3×1080 Ti 的机器上实测通过：Cartpole 和 Unitree Go2 平地行走都训练成功，单卡和三卡都能跑。

官方默认依赖是 CUDA 13，只支持 sm\_75 以上的显卡，所以按官方步骤直接装会失败。本文的方案做了四处调整：

1. torch 换成 2.11.0+cu126。
2. warp-lang 换成 1.17.0+cu12。
3. 通过一个 `.pth` 启动钩子关掉 Warp 的 MathDx 和反向 kernel。
4. 多卡训练时设置 `NCCL_P2P_DISABLE=1`。

适用范围：只做物理仿真训练，不包括 RTX 渲染、相机任务和 PhysX 后端。这套组合没有经过 NVIDIA 官方验证。

## 与 `projects/` 下工程的关系

本文搭的是 Isaac Lab 仓库自带的环境 `IsaacLab/env_isaaclab`，用来跑官方任务（如下文的 Cartpole、Go2）。

`projects/` 下的训练工程（如 [g1_locomotion](../projects/g1_locomotion/README.md)）各有独立的环境：

- 在工程目录执行 `uv sync` 即可，torch cu126 和 warp cu12 已写在工程的 `pyproject.toml` 里；
- Warp 的三个开关由工程包里的 `warp_compat.py` 在导入时自动关闭，不需要本文的 `.pth` 钩子；
- 因此本文的第 2～6 步和"Pascal 兼容配置"一节都不需要做，只要求已检出 Isaac Lab v3.0.0（第 1 步）。

本文后面的驱动要求、多卡 `NCCL_P2P_DISABLE=1`、性能数据和常见问题，对两种环境都适用。

## 前置条件

下表是验证时用的环境。驱动版本是硬性要求，其余是验证过的配置。

| 项目 | 验证环境 | 要求 |
| --- | --- | --- |
| GPU | 3× GTX 1080 Ti，11 GB，sm\_61 | Pascal（sm\_60/61）及以上 |
| NVIDIA 驱动 | 580.159.04 | ≥ 580.65.06。580 是支持 Pascal 的最后一个驱动分支 |
| 系统 | Ubuntu 24.04，x86\_64 | Linux x86\_64 |
| 内存 | 125 GB | 单卡训练建议 ≥ 32 GB |
| Python | 3.12（由 uv 创建） | 必须是 3.12 |
| 工具 | uv、git、cmake、gcc/g++ | 有 cmake 时安装脚本不会调用 `sudo apt` |
| 网络 | 通过代理访问 GitHub、PyPI、download.pytorch.org | torch 的 cu126 依赖包加起来有好几个 GB |

不需要单独安装 CUDA Toolkit。torch 和 warp 的 wheel 都自带运行时库。

## 安装步骤

整个安装大约需要 30 到 60 分钟，主要时间花在下载 torch 的 CUDA 依赖上。第 2 步起的命令都在 Isaac Lab 仓库根目录下执行。

**1. 克隆 v3.0.0**

```bash
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
```

**2. 修改安装脚本，让 torch 的 CUDA 版本可配置**

官方脚本在 `source/isaaclab/isaaclab/cli/commands/install.py` 里把 `cuda_tag = "cu130"` 写死了。改成从环境变量读取，默认值不变：

```bash
sed -i 's/    cuda_tag = "cu130"/    cuda_tag = os.environ.get("ISAACLAB_TORCH_CUDA_TAG", "cu130")/' \
    source/isaaclab/isaaclab/cli/commands/install.py
grep -n 'ISAACLAB_TORCH_CUDA_TAG' source/isaaclab/isaaclab/cli/commands/install.py   # 应输出 1 行
```

**3. 创建虚拟环境**

```bash
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate
```

**4. 先单独安装 torch cu126**

download.pytorch.org 下载经常超时，所以单独装这一步，并把超时时间调长。装好之后，安装脚本会检测到版本一致而跳过这一步。

```bash
UV_HTTP_TIMEOUT=600 uv pip install --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.11.0 torchvision==0.26.0
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.11.0+cu126 True
```

**5. 运行官方安装脚本（核心模块 + rsl-rl）**

```bash
ISAACLAB_TORCH_CUDA_TAG=cu126 UV_HTTP_TIMEOUT=600 ./isaaclab.sh -i 'rl[rsl-rl]'
```

日志最后应该出现 `PyTorch 2.11.0+cu126 already installed.`。如果需要其他强化学习框架，可以把参数换成 `rl[skrl]` 等。

**6. 把 warp 换成 cu12 版本**

安装脚本会从 PyPI 装上 cu13 版的 `warp-lang 1.17.0`，需要换成 GitHub Release 上的 cu12 版本：

```bash
uv pip install --reinstall --no-deps \
    "https://github.com/NVIDIA/warp/releases/download/v1.17.0/warp_lang-1.17.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
```

以后每次重新运行 `./isaaclab.sh -i`，warp 都会被换回 cu13 版本，要再做一遍这一步。

**7. 检查关键版本**

```bash
uv pip list | grep -E '^(torch|torchvision|warp-lang|newton|mujoco|mujoco-warp|rsl-rl-lib) '
```

应看到：torch `2.11.0+cu126`、warp-lang `1.17.0+cu12`、newton `1.6.1`、mujoco 和 mujoco-warp `3.12.0`、rsl-rl-lib `5.5.1`。

## Pascal 兼容配置

在 1080 Ti 上，Warp 必须关掉三个开关，否则 MuJoCo Warp 和 Newton 的 kernel 会编译失败。下面用 `.pth` 启动钩子实现：虚拟环境里的 Python 每次启动时自动设置这三个开关，不需要改 Isaac Lab 源码。

| 开关 | 不关的后果 | 代价 |
| --- | --- | --- |
| `enable_mathdx_solver = False` | `tile_cholesky_inplace` 报 `Failed to compile LTO 'potrf_..._61_...'`，因为 MathDx（cuSolverDx）不支持 sm\_61 | 改用 Warp 原生实现，矩阵分解稍慢 |
| `enable_mathdx_gemm = False` | 同上，影响 `tile_matmul` | 同上 |
| `enable_backward = False` | Newton 的反向 kernel 参数共 5986 字节，超过 Pascal 的 4096 字节上限，报 `Formal parameter space overflowed` | 不能对仿真求梯度，强化学习训练用不到 |

在虚拟环境激活的状态下，创建这两个文件：

```bash
SP=env_isaaclab/lib/python3.12/site-packages
cat > $SP/pascal_warp_compat.py <<'EOF'
"""Pascal (sm_61) compatibility for Warp, loaded at interpreter start.

Set PASCAL_WARP_COMPAT=0 to turn this off.
"""
import os

if os.environ.get("PASCAL_WARP_COMPAT", "1") != "0":
    try:
        import warp as _wp

        _wp.config.enable_mathdx_solver = False
        _wp.config.enable_mathdx_gemm = False
        _wp.config.enable_backward = False
    except Exception:
        pass
EOF
echo "import pascal_warp_compat" > $SP/pascal_warp_compat.pth
```

验证是否生效：

```bash
python -c "import warp as wp; print(wp.config.enable_mathdx_solver, wp.config.enable_mathdx_gemm, wp.config.enable_backward)"
# 应输出：False False False
```

钩子只在这个虚拟环境里生效。代价是每次启动 Python 都会先导入 warp，多花大约半秒。

## 验证训练

装完后先跑 Cartpole，大约 2 分钟就能确认整条训练链路是通的；再跑 Go2 行走任务，确认真实机器人任务也没问题。

**Cartpole**

```bash
CUDA_VISIBLE_DEVICES=2 isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
    --num_envs 4096 --max_iterations 150 physics=newton_mjwarp
```

预期结果：约 74 秒训练完。`Mean episode length` 从约 30 升到上限 300，`success_rate` 达到 1.0。

**Unitree Go2 平地行走**

这个任务默认就用 `newton_mjwarp` 后端，不用额外指定。第一次运行会从网上下载机器人模型资产。

```bash
CUDA_VISIBLE_DEVICES=2 isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 \
    --num_envs 4096 --max_iterations 300
```

预期结果：约 7.5 分钟训练完。`Mean reward` 从约 -2 升到约 24，`error_vel_xy` 从约 0.89 降到约 0.18。300 轮只是验证，完整训练通常要上千轮。

训练日志和 checkpoint 在 `logs/rsl_rl/<实验名>/<时间戳>/` 下，比如 `logs/rsl_rl/unitree_go2_flat/2026-12-15_17-09-44/`。

**长时间训练建议在 tmux 会话里运行**：SSH 断开、终端关闭都不会把训练带掉，之后可以随时回到训练画面。

```bash
tmux new -s go2-train                  # 新建会话，在会话里执行下面两行
source env_isaaclab/bin/activate       # 新会话不一定继承外面已激活的环境，进去后要再激活一次
CUDA_VISIBLE_DEVICES=2 isaaclab train --rl_library rsl_rl \
    --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 4096 2>&1 | tee train.log
# 按 Ctrl+B 松开后再按 D 脱离会话；tmux attach -t go2-train 回来，在里面按 Ctrl+C 停止
```

## 多卡训练

多卡训练用 `isaaclab train_multigpu`，必须设置 `NCCL_P2P_DISABLE=1`。否则会卡在 `Synchronizing parameters for rank 0`：三张卡都显示 100% 占用，但训练不往下走。

```bash
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1,2 isaaclab train_multigpu --rl_library rsl_rl --num_gpus 3 \
    --task Isaac-Velocity-Flat-UnitreeGo2 --num_envs 4096
```

`--num_envs` 是**每张卡**上的环境数，上面的命令一共开 12288 个环境。

卡死的原因是机器的 PCIe 拓扑。用 `nvidia-smi topo -m` 可以看到：GPU 0 和 GPU 1 之间是 `PIX`（同一个 PCIe 交换器），它们和 GPU 2 之间是 `SYS`（跨 CPU 插槽、跨 NUMA 节点）。GTX 1080 Ti 跨插槽做 P2P 直连会卡住。关掉 P2P 以后，数据改走主机内存中转。由于强化学习每轮只同步一次梯度，实测三卡仍接近线性扩展。

只用 GPU 0 和 1 两张卡时，P2P 可能不会卡住，但没有实测过，建议同样加上这个变量。

## 性能参考

单张 1080 Ti 跑 Go2 行走任务大约每秒 7 万步，三卡大约每秒 20 万步。瓶颈在 GPU 算力，不在显存。以下数据都是 2026-12-15 用本文的配置测得的。

| 任务 | GPU 数 | 每卡环境数 | 吞吐量（步/秒） | 单卡显存峰值 |
| --- | --- | --- | --- | --- |
| Cartpole（Direct） | 1 | 4096 | 约 166,000 | — |
| Go2 平地行走 | 1 | 4096 | 约 70,000 | 0.9 GB |
| Go2 平地行走 | 1 | 16384 | 约 90,000 | 2.7 GB |
| Go2 平地行走 | 3 | 4096 | 约 200,000（总和） | 约 0.9 GB |

单卡环境数从 4096 提高到 16384，吞吐量只多了约 30%，说明 GPU 已接近算力上限。按单卡 4096 环境计算，Go2 平地训练 1500 轮大约需要 40 分钟。这些数字只来自平地任务，崎岖地形和人形机器人会更慢，尚未测试。

## 常见问题与限制

下表除 `no kernel image` 一行外，都是搭建过程中实际遇到的问题；那一行是装错 CUDA 版本时的典型报错。

| 现象 | 原因 | 解决方法 |
| --- | --- | --- |
| `Failed to download nvidia-...-cu12`、`operation timed out` | download.pytorch.org 下载超时 | 设置 `UV_HTTP_TIMEOUT=600` 后重试，并按安装步骤第 4 步先单独装 torch |
| `Failed to compile LTO 'potrf_..._61_...'` | MathDx 不支持 sm\_61 | 检查 `.pth` 启动钩子是否生效 |
| `Formal parameter space overflowed (... max 4096 bytes)` | kernel 参数超过 Pascal 的 4096 字节上限。已知两个来源：Newton 的反向 kernel；MuJoCo 自带碰撞检测的 CCD kernel（4124 字节） | 先检查 `enable_backward` 是否为 False；仍报错时，在物理配置里设 `use_mujoco_contacts=False`，改用 Newton 的碰撞检测 |
| `CUDA error: no kernel image is available` | 装的是 cu13 版的 torch 或 warp | 按安装步骤第 7 步检查版本，重做第 4 步或第 6 步 |
| `unrecognized arguments: --headless` | 3.0 去掉了这个参数 | 直接删掉，默认就是无界面模式 |
| 多卡训练卡在 `Synchronizing parameters` | NCCL 跨 NUMA 节点做 P2P 时卡住 | 设置 `NCCL_P2P_DISABLE=1` |
| 进程内存暴涨，桌面（GNOME）崩溃 | 主机内存耗尽。搭建时遇到的一次，是直接调用 `mujoco_warp.put_data` 时把按单个世界计算的 `njmax`/`nconmax` 当成总量传了 | 按每个环境的量传 `njmax`/`nconmax`；跑大规模任务时用 `free -h` 留意内存 |

**限制**

- 只支持物理仿真训练：RTX 渲染、相机任务和 PhysX 后端都需要 Isaac Sim，在这套环境里用不了。
- 可视化首选 `--viz viser`，在浏览器里查看，不需要图形驱动。本机驱动没有装 NVIDIA 的 OpenGL/EGL 库，`--viz newton_gl` 和录视频只能用 Mesa 的 CPU 软件渲染，较慢；做法见 [g1_locomotion 使用说明](../projects/g1_locomotion/docs/使用说明.md#录制视频)。
- 未经官方验证：只实测了 Cartpole 和 Go2 平地行走。其他任务可能碰到新的 kernel 兼容问题，特征和上面的前两行报错类似。
- 升级受限：580 是支持 Pascal 的最后一个驱动分支。Isaac Lab 或 Warp 一旦不再提供 CUDA 12 版本，这套方案就无法跟着升级。

**参考资料**

- [Isaac Lab v3.0.0 安装文档](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)
- [Isaac Lab Newton 后端说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/physics-backends/newton.html)
- [Warp 兼容性说明](https://nvidia.github.io/warp/v1.17/user_guide/compatibility.html)
- [Warp v1.17.0 Release（cu12 wheel）](https://github.com/NVIDIA/warp/releases/tag/v1.17.0)
