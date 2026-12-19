#!/usr/bin/env bash
# 导出部署用的策略：调用 Isaac Lab 官方的 LEAPP 导出（isaaclab leapp export）。
#
# 用法：scripts/export.sh [--checkpoint <绝对路径>/model_N.pt]
# 不指定检查点时取最新一次训练的最新检查点。
# 输出在检查点所在运行目录下的 G1Locomotion-Velocity-Flat-G1/，sim2sim 直接读取。
# ONNX 内含观测处理、动作处理和 PD 增益，输入原始状态即可得到关节目标角；导出时会自动校验。
# 导出后再从训练配置生成 deploy_config.yaml（复位姿态、转子惯量、力矩上限、倒地判定等 LEAPP 不导出的设置），
# 并记下官方导出实际加载的检查点。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
TASK=G1Locomotion-Velocity-Flat-G1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1  # 输出经过 tee，不缓冲才能实时显示
LOG="$(mktemp)"
trap 'rm -f "${LOG}"' EXIT

# 官方入口在当前目录的 logs/ 下查找检查点。
cd "${PROJECT_DIR}"
.venv/bin/isaaclab leapp export --rl_library rsl_rl --task "${TASK}" --device cuda:0 "$@" 2>&1 | tee "${LOG}"

# 官方导出加载检查点时打印这一行，从中取出实际导出的检查点。
CHECKPOINT="$(sed -n 's/^\[INFO\]: Loading model checkpoint from: //p' "${LOG}" | tail -1)"
[[ -n "${CHECKPOINT}" ]] || { echo "错误：官方导出没有加载检查点，见上面的输出。" >&2; exit 1; }
.venv/bin/python -m g1_locomotion.deploy_config --task "${TASK}" --checkpoint "${CHECKPOINT}"
