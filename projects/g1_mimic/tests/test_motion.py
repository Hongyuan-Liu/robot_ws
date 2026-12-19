"""动作数据：csv 读取与重采样、课程 npz 转 csv。纯 CPU，不需要仿真。"""

import math

import numpy as np
import torch

from g1_mimic.assets.g1 import G1_SDK_JOINT_NAMES
from g1_mimic.motion.course_npz import PHYSX_JOINT_NAMES, course_npz_to_csv
from g1_mimic.motion.csv_motion import CsvMotion, load_csv, resample


def _write_course_npz(path, num_frames=4):
    """课程格式：关节按 PhysX 广度优先顺序，四元数 wxyz。关节角取各自在 PhysX 顺序中的序号，便于检查重排。"""
    body_pos = np.zeros((num_frames, 30, 3), dtype=np.float32)
    body_pos[:, 0] = [0.1, 0.2, 0.8]
    body_quat = np.zeros((num_frames, 30, 4), dtype=np.float32)
    body_quat[..., 0] = 1.0  # wxyz 单位四元数
    joint_pos = np.tile(np.arange(29, dtype=np.float32), (num_frames, 1))
    np.savez(path, fps=np.array([50]), joint_pos=joint_pos, body_pos_w=body_pos, body_quat_w=body_quat)


def test_csv_roundtrip_identity_quat(tmp_path):
    _write_course_npz(tmp_path / "course.npz")
    frames = course_npz_to_csv(tmp_path / "course.npz", tmp_path / "motion.csv")
    rows = np.loadtxt(tmp_path / "motion.csv", delimiter=",")
    assert frames == 4
    assert rows.shape == (4, 36)
    np.testing.assert_allclose(rows[0, :3], [0.1, 0.2, 0.8], atol=1e-6)
    np.testing.assert_allclose(rows[0, 3:7], [0.0, 0.0, 0.0, 1.0])  # csv 为 xyzw


def test_course_joint_reorder(tmp_path):
    _write_course_npz(tmp_path / "course.npz")
    course_npz_to_csv(tmp_path / "course.npz", tmp_path / "motion.csv")
    joints = np.loadtxt(tmp_path / "motion.csv", delimiter=",")[0, 7:]
    expected = [PHYSX_JOINT_NAMES.index(name) for name in G1_SDK_JOINT_NAMES]
    np.testing.assert_allclose(joints, expected)


def test_load_csv_frame_range(tmp_path):
    _write_course_npz(tmp_path / "course.npz")
    course_npz_to_csv(tmp_path / "course.npz", tmp_path / "motion.csv")
    motion = load_csv(tmp_path / "motion.csv", fps=50, frame_range=(2, 3))  # 从 1 开始计，两端都包含
    assert motion.joint_pos.shape == (2, 29)
    assert motion.fps == 50


def _constant_yaw_motion(num_frames, fps, yaw_rate):
    t = torch.arange(num_frames, dtype=torch.float32) / fps
    half = 0.5 * yaw_rate * t
    quat = torch.stack([torch.zeros_like(t), torch.zeros_like(t), torch.sin(half), torch.cos(half)], dim=-1)  # xyzw
    pos = torch.stack([t, torch.zeros_like(t), torch.full_like(t, 0.8)], dim=-1)
    joints = torch.zeros(num_frames, 29)
    return CsvMotion(root_pos=pos, root_quat=quat, joint_pos=joints, fps=fps)


def test_resample_same_fps_keeps_frames():
    motion = _constant_yaw_motion(11, 50, 0.5)
    out = resample(motion, output_fps=50)
    # 与上游相同：times = arange(0, duration, dt)，duration = (N-1)/fps，所以输出 N-1 帧
    assert out.root_pos.shape[0] == 10
    assert out.fps == 50
    torch.testing.assert_close(out.root_pos[0], motion.root_pos[0])
    torch.testing.assert_close(out.root_lin_vel[:, 0], torch.ones(10), atol=1e-4, rtol=0)


def test_resample_constant_yaw_rate():
    motion = _constant_yaw_motion(61, 60, 0.5)
    out = resample(motion, output_fps=50)
    torch.testing.assert_close(out.root_ang_vel[:, 2], torch.full((out.root_ang_vel.shape[0],), 0.5), atol=1e-3, rtol=0)
    assert math.isclose(out.joint_vel.abs().max().item(), 0.0)
