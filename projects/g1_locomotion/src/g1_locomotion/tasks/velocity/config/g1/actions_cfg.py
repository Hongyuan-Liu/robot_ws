"""动作：29 维策略输出转为关节目标角，目标角 = 默认角 + 0.25 × 动作，不裁剪。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


@configclass
class ActionsCfg:
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],  # 全部 29 个关节，按机器人运行时的关节顺序
        scale=0.25,
        use_default_offset=True,  # 以 assets/g1.py 的初始关节角为偏置
    )
