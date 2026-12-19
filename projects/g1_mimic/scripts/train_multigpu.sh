#!/usr/bin/env bash
# 多卡训练：每块 GPU 一个进程，每轮合并各卡梯度更新同一个策略。
#
# 用法：scripts/train_multigpu.sh [官方 isaaclab train_multigpu 参数...]
# 默认 6700 轮：3 卡 × 4096 环境，总样本量与单卡 20000 轮相当。
# 卡数取 CUDA_VISIBLE_DEVICES 中的设备数（默认 0,1,2）；--num_envs 是每块卡的环境数。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
# 本机 GPU 2 与 GPU 0、1 不在同一 NUMA 节点，开启显卡直连（P2P）时 NCCL 会卡在同步。
export NCCL_P2P_DISABLE=1
source "${PROJECT_DIR}/scripts/software_gl.sh"

NUM_GPUS="$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES}" | grep -c .)"
cd "${PROJECT_DIR}"  # 日志写到工程目录的 logs/ 下
exec .venv/bin/isaaclab train_multigpu \
    --num_gpus "${NUM_GPUS}" \
    --rl_library rsl_rl \
    --task G1Mimic-Tracking-Dance1-G1 \
    --num_envs 4096 \
    --max_iterations 6700 \
    --viz none \
    "$@"
