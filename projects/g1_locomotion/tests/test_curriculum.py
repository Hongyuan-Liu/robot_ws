"""速度课程：触发时机、成绩判断、扩大幅度和上限。课程读取 Isaac Lab 的内部字段 _episode_sums，升级框架时用它核对。"""

import unittest
from types import SimpleNamespace

import torch

from isaaclab.utils import string_to_callable

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


class NativeCurriculumTests(unittest.TestCase):
    def test_native_weighted_episode_sums_drive_original_curriculum(self):
        cfg = G1VelocityEnvCfg().curriculum.velocity
        ranges = SimpleNamespace(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1))
        command = SimpleNamespace(
            cfg=SimpleNamespace(
                ranges=ranges, limit_ranges=SimpleNamespace(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3))
            )
        )
        env = SimpleNamespace(
            num_envs=2,
            device="cpu",
            max_episode_length=1000,
            max_episode_length_s=20.0,
            common_step_counter=999,
            command_manager=SimpleNamespace(get_term=lambda name: command),
            reward_manager=SimpleNamespace(
                _episode_sums={"track_linear": torch.tensor([20.0, 1.0])},
                get_term_cfg=lambda name: SimpleNamespace(weight=1.0),
            ),
        )
        function = string_to_callable(cfg.func) if isinstance(cfg.func, str) else cfg.func
        function(env, torch.tensor([0]), **cfg.params)
        self.assertEqual(ranges.lin_vel_x, (-0.1, 0.1))
        env.common_step_counter = 1000
        function(env, torch.tensor([1]), **cfg.params)
        self.assertEqual(ranges.lin_vel_x, (-0.1, 0.1))
        function(env, torch.tensor([0]), **cfg.params)
        self.assertAlmostEqual(ranges.lin_vel_x[1], 0.2)
        for step in range(2, 21):
            env.common_step_counter = step * 1000
            function(env, torch.tensor([0]), **cfg.params)
        self.assertAlmostEqual(ranges.lin_vel_x[0], -0.5)
        self.assertAlmostEqual(ranges.lin_vel_x[1], 1.0)
        self.assertAlmostEqual(ranges.lin_vel_y[1], 0.3)
        self.assertEqual(ranges.ang_vel_z, (-0.1, 0.1))


if __name__ == "__main__":
    unittest.main()
