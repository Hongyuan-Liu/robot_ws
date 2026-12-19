"""跟踪任务的 MDP：官方 isaaclab.envs.mdp 的全部组件，加上本任务专用的命令、观测、奖励、终止和事件。"""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .commands import MotionCommand, MotionCommandCfg
from .events import randomize_joint_default_pos
from .observations import motion_anchor_ori_b, motion_anchor_pos_b, robot_body_ori_b, robot_body_pos_b
from .rewards import (
    motion_global_anchor_orientation_error_exp,
    motion_global_anchor_position_error_exp,
    motion_global_body_angular_velocity_error_exp,
    motion_global_body_linear_velocity_error_exp,
    motion_relative_body_orientation_error_exp,
    motion_relative_body_position_error_exp,
)
from .terminations import bad_anchor_ori, bad_anchor_pos_z_only, bad_motion_body_pos_z_only
