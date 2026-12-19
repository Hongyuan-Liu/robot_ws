#!/usr/bin/env bash
# 速度跟踪任务的 sim2sim 批量评估：在 MuJoCo 中用固定速度命令运行策略，输出指标、CSV 和视频。
#
# 用法：scripts/eval_velocity.sh <导出目录> [--command VX VY WZ] [--output r.json] [--csv r.csv] [--video walk.mp4]
# 部署配置取导出目录里的 deploy_config.yaml；录视频且本机没有 NVIDIA OpenGL 库时加 SOFTWARE_GL=1。
set -euo pipefail

exec "$(realpath "$(dirname "$0")/..")/.venv/bin/python" -m sim2sim.eval_velocity "$@"
