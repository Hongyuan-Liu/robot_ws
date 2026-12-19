"""环境配置：组合各部分配置，设置仿真节奏和演示模式。"""

from isaaclab_visualizers.viser import ViserVisualizerCfg

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .curriculum_cfg import CurriculumCfg
from .events_cfg import EventsCfg
from .observations_cfg import ObservationsCfg
from .physics_cfg import G1PhysicsCfg
from .rewards_cfg import RewardsCfg
from .scene_cfg import FlatSceneCfg
from .terminations_cfg import TerminationsCfg


@configclass
class G1VelocityEnvCfg(ManagerBasedRLEnvCfg):
    scene: FlatSceneCfg = FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.seed = 42
        # 物理步 0.005 s，每 4 个物理步做一次决策：策略 50 Hz，20 s 回合最多 1000 步。
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.render_interval = self.decimation
        self.sim.physics = G1PhysicsCfg()
        # 机器人默认摩擦 1.0。训练时由事件随机化为 0.3～1.0，评估时关闭随机化即为 1.0；
        # 不能沿用地面材质，地面摩擦为 0（见 scene_cfg.py）。
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
        self.sim.visualizer_cfgs = ViserVisualizerCfg()  # 默认查看器，可用 --viz 覆盖

    def play_mode(self):
        """官方 play 入口调用。与宇树相同：减少环境数、命令直接取最大范围，保留噪声和随机化。"""
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
