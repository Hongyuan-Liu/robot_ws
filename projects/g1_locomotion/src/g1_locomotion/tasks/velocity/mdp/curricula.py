"""速度课程：线速度跟踪成绩达标时，扩大前后、侧向速度命令的采样范围（宇树原版逻辑）。"""

import torch


def lin_vel_cmd_levels(env, env_ids, command_name, reward_name, threshold, increment):
    """每个完整回合长度检查一次：本批重置环境的回合平均成绩 > weight × threshold 时，
    lin_vel_x、lin_vel_y 两端各扩大 increment，不超过 limit_ranges；转向范围不变。

    返回当前前向速度上限，供课程管理器写日志。
    """
    command = env.command_manager.get_term(command_name)
    reward_cfg = env.reward_manager.get_term_cfg(reward_name)
    # 直接读取框架的回合累计奖励（已乘权重和步长），除以回合时长得到每秒成绩。
    # _episode_sums 是 Isaac Lab v3.0.0 的内部字段，升级框架时要核对。
    score = env.reward_manager._episode_sums[reward_name][env_ids].mean() / env.max_episode_length_s
    if env.common_step_counter % env.max_episode_length == 0 and score > reward_cfg.weight * threshold:
        for name in ("lin_vel_x", "lin_vel_y"):
            low, high = getattr(command.cfg.limit_ranges, name)
            bounds = torch.tensor(getattr(command.cfg.ranges, name), device=env.device)
            bounds += torch.tensor([-increment, increment], device=env.device)
            setattr(command.cfg.ranges, name, bounds.clamp(low, high).tolist())
    return torch.tensor(command.cfg.ranges.lin_vel_x[1], device=env.device)
