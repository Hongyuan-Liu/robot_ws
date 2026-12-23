"""命令：机器人要跟踪的目标速度（机体坐标系下的前后、侧向速度和转向角速度）。"""

from isaaclab.envs import mdp
from isaaclab.utils import configclass


@configclass
class VelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    """在官方均匀采样速度命令上增加 limit_ranges：速度课程扩大 ranges 时的上限。"""

    limit_ranges: mdp.UniformVelocityCommandCfg.Ranges = mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.5, 1.0),  # m/s
        lin_vel_y=(-0.3, 0.3),  # m/s
        ang_vel_z=(-1.0, 1.0),  # rad/s；转向不参与课程，训练一开始就用这个范围
    )


@configclass
class CommandsCfg:
    base_velocity = VelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),  # 每 10 s 换一次目标，回合重置时也会换
        # 10% 的概率目标为 0，练习原地站立。官方和宇树是 2%；转向练满 ±1.0 后零命令附近几乎都要
        # 踏步转身，2% 时训练后期零命令会变成原地踏步并前漂
        rel_standing_envs=0.1,
        heading_command=False,  # 直接采样转向角速度，不用目标朝向
        rel_heading_envs=1.0,  # heading_command=False 时不生效
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(  # 训练初始范围：线速度由速度课程逐步扩大
            lin_vel_x=(-0.1, 0.1),
            lin_vel_y=(-0.1, 0.1),
            # 转向直接用完整范围，取官方 Isaac Lab G1 平地任务的值；原先 ±0.1 时原地转向没学会
            ang_vel_z=(-1.0, 1.0),
        ),
    )
