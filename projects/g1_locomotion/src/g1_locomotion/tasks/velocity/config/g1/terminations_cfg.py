"""终止：超时为截断（truncated），根部过低或倾斜过大为失败（terminated）。"""

from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass


@configclass
class TerminationsCfg:
    timeout = TerminationTermCfg(func=mdp.time_out, time_out=True)
    low_height = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2},  # 根部世界高度，m
    )
    tilt = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.8},  # 机体 Z 轴与竖直方向的夹角，rad（约 46°）
    )
