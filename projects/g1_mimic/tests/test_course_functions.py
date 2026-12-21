"""作业一两个函数的补充测试：课程测试没覆盖的边界情况。

复用课程测试里的替身环境（Isaac Lab 2.x 接口的模拟），对提交文件 docs/lessons/6/submission/P1_commands_todo.py 运行。
课程材料不在仓库里，缺少时整个文件跳过。
"""

import dataclasses
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
LESSON_DIR = PROJECT_DIR.parents[1] / "docs/lessons/6"
COURSE_DIR = LESSON_DIR / "实践9"
SUBMISSION = LESSON_DIR / "submission/P1_commands_todo.py"

if not (COURSE_DIR / "bymic_commands_isaaclab_test.py").is_file() or not SUBMISSION.is_file():
    pytest.skip("课程材料或提交文件不存在", allow_module_level=True)

sys.path.insert(0, str(COURSE_DIR))
import bymic_commands_isaaclab_test as course  # noqa: E402


@pytest.fixture
def command():
    # 课程的替身会改写 sys.modules 里的 isaaclab 和 dataclasses.MISSING，测试结束后恢复，避免影响其他测试。
    saved_modules, saved_missing = dict(sys.modules), dataclasses.MISSING
    course.install_isaaclab_stubs()
    module, _ = course.load_target_module(str(SUBMISSION))
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            motion_file = os.path.join(temp_dir, "toy_motion.npz")
            course.write_motion_file(motion_file)
            yield course.make_command(module, motion_file)
    finally:
        sys.modules.clear()
        sys.modules.update(saved_modules)
        dataclasses.MISSING = saved_missing


def test_adaptive_sampling_without_failures(command):
    """没有任何环境失败时，采样退化为均匀分布：概率仍归一，帧号不越界，归一化熵为 1。"""
    command._env.termination_manager.terminated[:] = False
    command.bin_failed_count.zero_()
    env_ids = torch.arange(command.num_envs)

    torch.manual_seed(0)
    command._adaptive_sampling(env_ids)

    assert command.time_steps.min() >= 0
    assert command.time_steps.max() <= command.motion.time_step_total - 1
    assert torch.allclose(command.metrics["sampling_entropy"], torch.ones(command.num_envs))
    assert torch.equal(command._current_bin_failed, torch.zeros_like(command._current_bin_failed))


def test_update_command_wraps_at_end(command):
    """所有环境都在最后一帧时，推进一帧后全部重新采样，帧号回到合法范围。"""
    command._env.termination_manager.terminated[:] = False
    command.time_steps[:] = command.motion.time_step_total - 1

    torch.manual_seed(0)
    command._update_command()

    assert torch.all(command.time_steps < command.motion.time_step_total)
    assert torch.all(command.time_steps >= 0)
