"""观测：策略网络（policy）和价值网络（critic）的输入，各项保留 5 帧历史。

处理顺序：读取 → 加噪声（启用时）→ 乘 scale → 按项拼接历史（每项内部从旧到新）。
"""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg


@configclass
class PolicyObservationsCfg(ObservationGroupCfg):
    """单帧 96 维（3 + 3 + 3 + 29 + 29 + 29），5 帧共 480 维；带噪声。"""

    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObservationTermCfg(
        func=mdp.joint_vel_rel, scale=0.05, noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5)
    )
    last_action = ObservationTermCfg(func=mdp.last_action)  # 上一次的原始动作，未乘 0.25、未加偏置

    def __post_init__(self):
        self.history_length = 5
        self.history_order = "term"
        self.concatenate_terms = True
        self.enable_corruption = True


@configclass
class CriticObservationsCfg(ObservationGroupCfg):
    """在策略观测前加机体线速度：单帧 99 维，5 帧共 495 维；不加噪声。"""

    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel)
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05)
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = 5
        self.history_order = "term"
        self.concatenate_terms = True
        self.enable_corruption = False


@configclass
class ObservationsCfg:
    # 组名须与 PPO 配置的 obs_groups 对应。
    policy: PolicyObservationsCfg = PolicyObservationsCfg()
    critic: CriticObservationsCfg = CriticObservationsCfg()
