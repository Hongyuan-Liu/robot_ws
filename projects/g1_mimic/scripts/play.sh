#!/usr/bin/env bash
# 策略演示：加载检查点运行策略，并导出 policy.pt / policy.onnx。
#
# 用法：scripts/play.sh [官方 isaaclab play 参数...]
# 默认加载最新检查点、1 个机器人（见 env_cfg.py 的 play_mode）、Viser 浏览器查看；可用 --checkpoint <绝对路径> 指定检查点。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
source "${PROJECT_DIR}/scripts/software_gl.sh"

cd "${PROJECT_DIR}"  # 官方 CLI 在当前目录的 logs/ 下查找检查点
exec .venv/bin/isaaclab play \
    --rl_library rsl_rl \
    --task G1Mimic-Tracking-Dance1-G1 \
    --checkpoint latest \
    --device cuda:0 \
    --viz viser \
    "$@"
