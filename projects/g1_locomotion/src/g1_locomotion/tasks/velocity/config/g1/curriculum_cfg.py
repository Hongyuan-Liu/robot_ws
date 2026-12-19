"""课程：线速度跟踪成绩达标时扩大前后、侧向速度命令的范围。"""

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from ... import mdp as task_mdp


@configclass
class CurriculumCfg:
    velocity = CurriculumTermCfg(
        func=task_mdp.lin_vel_cmd_levels,
        params={
            "command_name": "base_velocity",
            "reward_name": "track_linear",
            "threshold": 0.8,  # 回合平均成绩超过该奖励权重的 80% 才扩大
            "increment": 0.1,  # 每次两端各扩大 0.1 m/s，不超过 limit_ranges
        },
    )
