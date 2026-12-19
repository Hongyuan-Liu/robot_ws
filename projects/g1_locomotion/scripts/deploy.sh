#!/usr/bin/env bash
# 部署回放：在 Isaac Lab 仿真里运行 export.sh 生成的部署包（官方 isaaclab leapp deploy）。
# 不用 PyTorch 策略，而是按导出说明读取机器人状态、运行 ONNX、写回关节目标角和 PD 增益，
# 验证部署包能独立闭环控制机器人。
#
# 用法：scripts/deploy.sh [<导出目录>] [官方参数...]
# 不给导出目录时用最近一次导出。例如：scripts/deploy.sh --viz none
# 官方部署环境只有 1 个机器人，不判倒地、不推扰；命令每 10 s 重新采样，默认范围为演示模式的完整范围。
# 固定速度命令（例如一直以 0.5 m/s 前进）：把范围的上下限设成同一个值，
#   scripts/deploy.sh 'env.commands.base_velocity.ranges.lin_vel_x=[0.5,0.5]' \
#       'env.commands.base_velocity.ranges.lin_vel_y=[0,0]' 'env.commands.base_velocity.ranges.ang_vel_z=[0,0]'
# 在终端按 Ctrl+C 结束。
set -euo pipefail

PROJECT_DIR="$(realpath "$(dirname "$0")/..")"
TASK=G1Locomotion-Velocity-Flat-G1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1  # 部署循环不会自己结束，及时输出日志
source "${PROJECT_DIR}/scripts/software_gl.sh"

# 第一个参数是导出目录：既不是 --选项，也不是 a=b 形式的配置覆盖。
if [[ $# -gt 0 && "$1" != -* && "$1" != *=* ]]; then
    EXPORT_DIR="$(realpath "$1")"
    shift
else
    EXPORT_DIR="$(ls -td "${PROJECT_DIR}"/logs/rsl_rl/*/*/"${TASK}" 2>/dev/null | head -1)"
    [[ -n "${EXPORT_DIR}" ]] || { echo "错误：logs/ 下没有 ${TASK} 的导出，先运行 scripts/export.sh。" >&2; exit 1; }
fi
[[ -f "${EXPORT_DIR}/${TASK}.yaml" ]] || { echo "错误：${EXPORT_DIR} 中没有 ${TASK}.yaml，不是导出目录。" >&2; exit 1; }
echo "[deploy] 导出目录：${EXPORT_DIR}"

cd "${PROJECT_DIR}"
exec .venv/bin/isaaclab leapp deploy \
    --task "${TASK}" \
    --pipeline "${EXPORT_DIR}/${TASK}.yaml" \
    --device cuda:0 \
    --viz viser \
    'env.commands.base_velocity.ranges.lin_vel_x=[-0.5,1.0]' \
    'env.commands.base_velocity.ranges.lin_vel_y=[-0.3,0.3]' \
    'env.commands.base_velocity.ranges.ang_vel_z=[-0.2,0.2]' \
    "$@"  # 放在最后：同一项设置以后写的为准，用户传入的覆盖上面的默认范围
