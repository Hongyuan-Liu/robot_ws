"""摩擦约束：Newton 接触时取双方摩擦系数的较大值，地面摩擦不能高于机器人随机化的下限，
否则实际摩擦恒为地面值，摩擦随机化会悄悄失效（训练照常运行，看不出来）。"""

import unittest

from g1_locomotion.tasks.velocity.config.g1.env_cfg import G1VelocityEnvCfg


class FrictionTests(unittest.TestCase):
    def test_robot_side_friction_takes_effect(self):
        cfg = G1VelocityEnvCfg()
        ground = cfg.scene.terrain.physics_material.static_friction
        low, _ = cfg.events.material.params["static_friction_range"]
        self.assertLessEqual(ground, low)
        # 关闭随机化时（如评估），机器人用仿真默认材质，摩擦不能也是 0。
        self.assertEqual(cfg.sim.physics_material.static_friction, 1.0)


if __name__ == "__main__":
    unittest.main()
