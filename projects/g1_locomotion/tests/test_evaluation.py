"""评估统计 EpisodeQuota：每个环境统计相同的完整回合数，配额满后不再计分。"""

import unittest

from g1_locomotion.evaluation import EpisodeQuota


class EpisodeQuotaTests(unittest.TestCase):
    def test_equal_episodes_and_no_scoring_after_quota(self):
        quota = EpisodeQuota(num_envs=2, quota=1, step_dt=0.02)
        quota.update([1, 2], [0.1, 0.2], [0.2, 0.4], [0.3, 0.6], done=[True, False], failed=[True, False])
        self.assertFalse(quota.complete)
        with self.assertRaises(ValueError):  # 回合未完成时不能汇总
            quota.summary()
        # env0 已满配额，这一步的 100 不应计入；env1 累计两步后完成。
        quota.update([100, 4], [100, 0.4], [100, 0.8], [100, 1.0], done=[True, True], failed=[True, False])
        report = quota.summary()
        self.assertEqual(report["episodes_per_env"], [1, 1])
        self.assertAlmostEqual(report["mean_episode_linear_error_m_s"], (1 + 3) / 2)
        self.assertAlmostEqual(report["mean_episode_duration_s"], (0.02 + 0.04) / 2)
        self.assertEqual(report["failure_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
