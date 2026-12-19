#!/usr/bin/env bash
# 把机器人 USD 转成 sim2sim 可用的 MJCF（用 Newton，与 Isaac Lab 3.0 训练时读 USD 的方式相同）。
#
# 用法：scripts/usd2mjcf.sh <机器人.usd> <输出.xml>
# Newton 需要 MuJoCo 3.x，与本工具的 MuJoCo 4.x 冲突，所以由 uv 按 usd2mjcf.py 文件头的依赖
# 在独立的缓存环境中运行，第一次需要下载依赖。只用 CPU。
set -euo pipefail

exec uv run --script "$(realpath "$(dirname "$0")/..")/src/sim2sim/usd2mjcf.py" "$@"
