#!/usr/bin/env bash
# 完整播放评估：在官方 play 上挂评估回调（src/g1_mimic/evaluation.py），所有机器人从第 0 帧开始播完整段动作，
# 统计能完整跳完的个数和每个失败的时间、原因。
#
# 用法：scripts/evaluate.sh [--checkpoint <绝对路径>/model_N.pt] [--num_envs 32]
# 不指定检查点时取最新一次训练的最新检查点。
# 结果打印为一行 G1_MIMIC_EVAL_RESULT JSON，并写到检查点目录下的 eval/。
set -euo pipefail

exec "$(dirname "$0")/play.sh" \
    --viz none \
    --num_envs 32 \
    --external_callback g1_mimic.evaluation.install \
    "$@"
