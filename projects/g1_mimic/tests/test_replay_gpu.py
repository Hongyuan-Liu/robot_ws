"""csv → npz 回放的正运动学校验（需要 GPU，默认不跑：pytest -m gpu）。

用 Isaac Lab 3.0 回放课程动作，得到的刚体位姿应与课程 npz（Isaac Lab 2.x 生成）一致：
两者是同一个 G1 模型，只是关节和刚体的排列顺序不同。这同时验证了 PHYSX_JOINT_NAMES 的顺序。
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from g1_mimic.motion.course_npz import PHYSX_BODY_NAMES

PROJECT_DIR = Path(__file__).resolve().parents[1]
COURSE_NPZ = PROJECT_DIR.parents[1] / "docs/lessons/6/实践9/dance1_subject2.npz"
CSV = PROJECT_DIR / "motions/dance1_subject2.csv"

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not (COURSE_NPZ.is_file() and CSV.is_file()), reason="课程动作或 csv 不存在")
def test_regenerated_matches_course(tmp_path):
    out = tmp_path / "dance.npz"
    subprocess.run(
        [
            PROJECT_DIR / "scripts/csv_to_npz.sh",
            "-f",
            CSV,
            "--input_fps",
            "50",
            "--frame_range",
            "1",
            "500",
            "--output_name",
            out,
        ],
        check=True,
    )
    new = np.load(out)
    course = np.load(COURSE_NPZ)
    frames = new["body_pos_w"].shape[0]
    order = [list(new["body_names"]).index(name) for name in PHYSX_BODY_NAMES]  # 新 npz → 课程顺序

    pos_err = np.abs(new["body_pos_w"][:, order] - course["body_pos_w"][:frames]).max()
    q_new = new["body_quat_w"][:, order]  # xyzw
    q_course = course["body_quat_w"][:frames][..., [1, 2, 3, 0]]  # wxyz → xyzw
    angle_err = (2 * np.arccos(np.clip(np.abs((q_new * q_course).sum(-1)), 0, 1))).max()
    print(f"刚体位置最大误差 {pos_err:.2e} m，姿态最大误差 {angle_err:.2e} rad")
    assert pos_err < 1e-3
    assert angle_err < 1e-2
