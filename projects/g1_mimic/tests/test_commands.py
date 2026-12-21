"""3.0 版 MotionCommand：两个核心函数与提交文件一致；动作文件缺失或顺序不对时报错。"""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from g1_mimic.tasks.tracking.mdp.commands import MotionLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
COMMANDS = PROJECT_DIR / "src/g1_mimic/tasks/tracking/mdp/commands.py"
SUBMISSION = PROJECT_DIR.parents[1] / "docs/lessons/6/submission/P1_commands_todo.py"
FUNCTIONS = ("_adaptive_sampling", "_update_command")

JOINTS = ["a_joint", "b_joint", "c_joint"]
BODIES = ["root", "hand"]


def _function_bodies(path: Path) -> dict[str, str]:
    """两个函数的语法树（不含 docstring）：只比较代码，注释和 docstring 可以不同（提交文件不带讲解）。"""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MotionCommand")
    return {
        f.name: ast.dump(ast.Module(body=f.body[1:] if ast.get_docstring(f) else f.body, type_ignores=[]))
        for f in cls.body
        if isinstance(f, ast.FunctionDef) and f.name in FUNCTIONS
    }


@pytest.mark.skipif(not SUBMISSION.is_file(), reason="提交文件不存在")
def test_functions_identical_to_submission():
    ours, submitted = _function_bodies(COMMANDS), _function_bodies(SUBMISSION)
    assert set(ours) == set(FUNCTIONS)
    for name in FUNCTIONS:
        assert ours[name] == submitted[name], f"{name} 与提交文件不一致"


def _write_motion(path: Path, joint_names: list[str], body_names: list[str], frames: int = 3) -> None:
    np.savez(
        path,
        fps=np.array([50]),
        joint_pos=np.zeros((frames, len(joint_names)), np.float32),
        joint_vel=np.zeros((frames, len(joint_names)), np.float32),
        body_pos_w=np.zeros((frames, len(body_names), 3), np.float32),
        body_quat_w=np.tile(np.array([0, 0, 0, 1], np.float32), (frames, len(body_names), 1)),
        body_lin_vel_w=np.zeros((frames, len(body_names), 3), np.float32),
        body_ang_vel_w=np.zeros((frames, len(body_names), 3), np.float32),
        joint_names=np.array(joint_names),
        body_names=np.array(body_names),
    )


def test_loader_accepts_matching_names(tmp_path):
    _write_motion(tmp_path / "m.npz", JOINTS, BODIES)
    loader = MotionLoader(str(tmp_path / "m.npz"), torch.tensor([1]), "cpu", JOINTS, BODIES)
    assert loader.time_step_total == 3
    assert loader.body_pos_w.shape == (3, 1, 3)


def test_loader_rejects_wrong_joint_order(tmp_path):
    _write_motion(tmp_path / "m.npz", ["b_joint", "a_joint", "c_joint"], BODIES)
    with pytest.raises(ValueError, match="a_joint.*b_joint|b_joint.*a_joint"):
        MotionLoader(str(tmp_path / "m.npz"), torch.tensor([0]), "cpu", JOINTS, BODIES)


def test_loader_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="csv_to_npz.sh"):
        MotionLoader(str(tmp_path / "missing.npz"), torch.tensor([0]), "cpu", JOINTS, BODIES)


def test_randomize_joint_default_pos_shifts_default_and_action_offset():
    """关节零位随机化：默认关节角和动作偏移加上同一个随机量，且在给定范围内。"""
    from types import SimpleNamespace

    from g1_mimic.tasks.tracking.mdp.events import randomize_joint_default_pos

    default = torch.zeros(4, 3)
    asset = SimpleNamespace(data=SimpleNamespace(default_joint_pos=SimpleNamespace(torch=default)), device="cpu")
    action = SimpleNamespace(_offset=torch.zeros(4, 3))
    env = SimpleNamespace(
        scene={"robot": asset},
        num_envs=4,
        action_manager=SimpleNamespace(get_term=lambda name: action),
    )
    cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    randomize_joint_default_pos(env, torch.tensor([1, 3]), cfg, (-0.01, 0.01))

    assert torch.equal(default, action._offset)
    assert torch.all(default[[0, 2]] == 0)
    assert torch.all(default[[1, 3]].abs() <= 0.01) and torch.any(default[[1, 3]] != 0)


@pytest.mark.parametrize("from_first", [True, False])
def test_sample_start_frames_respects_start_from_first_frame(from_first):
    """演示和评估要从第 0 帧看整段动作；训练仍用自适应采样的起点。"""
    from types import SimpleNamespace

    from g1_mimic.tasks.tracking.mdp.commands import MotionCommand

    stub = SimpleNamespace(
        cfg=SimpleNamespace(start_from_first_frame=from_first), time_steps=torch.zeros(4, dtype=torch.long)
    )
    stub._adaptive_sampling = lambda env_ids: stub.time_steps.__setitem__(env_ids, 7)
    MotionCommand._sample_start_frames(stub, torch.tensor([1, 3]))
    expected = [0, 0, 0, 0] if from_first else [0, 7, 0, 7]
    assert stub.time_steps.tolist() == expected


def test_loader_selects_bodies_once(tmp_path):
    """刚体在加载时选好一次，之后每次读取都是同一个张量，不再对整段动作重新切片。"""
    _write_motion(tmp_path / "m.npz", JOINTS, BODIES)
    loader = MotionLoader(str(tmp_path / "m.npz"), torch.tensor([1]), "cpu", JOINTS, BODIES)
    for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        assert getattr(loader, name) is getattr(loader, name)
    assert loader.body_quat_w.shape == (3, 1, 4)


def test_tracked_body_ids():
    """奖励和终止用命令的公开方法取刚体位置：None 表示全部，否则按命令的刚体顺序。"""
    from types import SimpleNamespace

    from g1_mimic.tasks.tracking.mdp.commands import MotionCommand

    stub = SimpleNamespace(cfg=SimpleNamespace(body_names=["pelvis", "hand", "foot"]))
    assert MotionCommand.tracked_body_ids(stub, None) == [0, 1, 2]
    assert MotionCommand.tracked_body_ids(stub, ["foot", "pelvis"]) == [0, 2]
