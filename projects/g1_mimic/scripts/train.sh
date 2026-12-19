#!/usr/bin/env bash
# 单卡训练。默认 20000 轮（4096 环境），与上游的样本量相当。
#
# 用法：scripts/train.sh [官方 isaaclab train 参数...]
# 末尾参数原样交给官方 CLI，可覆盖下面的默认值，例如 --num_envs 32 --max_iterations 100。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source "${PROJECT_DIR}/scripts/software_gl.sh"

# 官方 CLI 把日志写到当前目录的 logs/ 下，所以先切到工程目录；--checkpoint 要用绝对路径。
cd "${PROJECT_DIR}"
exec .venv/bin/isaaclab train \
    --rl_library rsl_rl \
    --task G1Mimic-Tracking-Dance1-G1 \
    --device cuda:0 \
    --num_envs 4096 \
    --max_iterations 20000 \
    --viz none \
    "$@"
