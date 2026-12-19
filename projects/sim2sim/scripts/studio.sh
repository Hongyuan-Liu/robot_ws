#!/usr/bin/env bash
# sim2sim 交互演示：MuJoCo Studio Web Viewer，在浏览器里查看并用键盘控制策略。
#
# 用法：scripts/studio.sh <导出目录> [--port 8090] [--private]
# 然后在浏览器打开 http://<服务器地址>:8090 。
set -euo pipefail

exec "$(realpath "$(dirname "$0")/..")/.venv/bin/python" -m sim2sim.studio_play "$@"
