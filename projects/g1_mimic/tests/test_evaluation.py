"""完整播放评估：每个机器人只记第一次失败所在的帧。"""

import pytest
import torch

from g1_mimic.evaluation import FirstFailure


def test_first_failure_keeps_only_first_frame():
    tracker = FirstFailure(num_envs=3, total_frames=10, fps=50)
    tracker.update(
        frames=torch.tensor([4, 4, 4]),
        failed=torch.tensor([False, True, False]),
        reasons={"ee_body_pos": torch.tensor([False, True, False])},
    )
    tracker.update(
        frames=torch.tensor([0, 0, 5]),
        failed=torch.tensor([False, True, True]),
        reasons={"anchor_pos": torch.tensor([False, True, True])},
    )
    report = tracker.summary()
    assert report["completed"] == 1  # 只有第 0 个机器人没失败过
    assert report["num_envs"] == 3
    assert report["failure_times_s"] == [0.08, 0.1]  # 帧 4 和帧 5，按 50 帧/秒
    assert report["first_failure_reasons"] == {"ee_body_pos": 1, "anchor_pos": 1}


def test_first_failure_rejects_bad_sizes():
    with pytest.raises(ValueError):
        FirstFailure(num_envs=0, total_frames=10, fps=50)
