#!/usr/bin/env bash
# 鲁棒性评估：在官方 play 上挂评估回调（src/g1_locomotion/robust_evaluation.py），一次运行测完 9 个固定命令和一段命令切换。
#
# 用法：scripts/evaluate_robust.sh [--checkpoint <绝对路径>/model_N.pt] [--robust_mode robust|nominal] [--seed N]
# 不指定检查点时取最新一次训练的最新检查点。
# robust（默认）保留训练时的推扰、随机化和观测噪声；nominal 的条件同 evaluate.sh。
# 默认 320 个环境，分成 10 组、每组 32 个；--num_envs 须为 10 的倍数。
# 结果打印为一行 G1_ROBUST_RESULT JSON，并写到检查点目录下的 eval/。
set -euo pipefail

exec "$(dirname "$0")/play.sh" \
    --viz none \
    --num_envs 320 \
    --external_callback g1_locomotion.robust_evaluation.install \
    "$@"
