#!/usr/bin/env bash
# 课程 npz → unitree csv。课程只提供了转换好的 npz，没有 csv；之后用 csv_to_npz.sh 在 Isaac Lab 3.0 中重新生成 npz。
#
# 用法：scripts/motion_from_course_npz.sh <课程npz> <输出csv>
# 例如：scripts/motion_from_course_npz.sh ../../docs/lessons/6/实践9/dance1_subject2.npz motions/dance1_subject2.csv
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
exec "${PROJECT_DIR}/.venv/bin/python" -m g1_mimic.motion.course_npz "$@"
