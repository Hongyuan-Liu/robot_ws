#!/usr/bin/env bash
# 定量评估：在官方 play 上挂评估回调（src/g1_locomotion/evaluation.py），用固定命令统计跟踪误差。
#
# 用法：scripts/evaluate.sh [--checkpoint <绝对路径>/model_N.pt] --eval_command 0.5 0 0
# 不指定检查点时取最新一次训练的最新检查点。
# 默认 16 个环境、每个环境 2 个完整回合（--eval_episodes 修改）。
# 结果打印为一行 G1_EVAL_RESULT JSON，并写到检查点目录下的 eval/。
set -euo pipefail

exec "$(dirname "$0")/play.sh" \
    --viz none \
    --num_envs 16 \
    --external_callback g1_locomotion.evaluation.install \
    "$@"
