#!/usr/bin/env bash
# csv → npz：在 Isaac Lab 3.0 中回放 unitree csv 动作，生成训练用的动作文件（src/g1_mimic/motion/replay.py）。
#
# 用法：scripts/csv_to_npz.sh -f <csv> [--input_fps 60] [--output_fps 50] [--output_name <npz>] [--frame_range S E]
# 例如：scripts/csv_to_npz.sh -f motions/dance1_subject2.csv --input_fps 50
# 不给 --output_name 时，输出到 csv 同目录的同名 .npz。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${PROJECT_DIR}/.venv/bin/python" -m g1_mimic.motion.replay --device cuda:0 --viz none "$@"
