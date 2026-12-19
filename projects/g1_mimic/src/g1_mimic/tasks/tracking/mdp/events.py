"""关节零位随机化：模拟真机关节标定误差。Isaac Lab 3.0 没有对应的官方事件，其余随机化直接用官方的。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import sample_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float],
    action_name: str = "joint_pos",
) -> None:
    """给默认关节角加上 [min, max] 内的均匀随机偏移（rad），并同步到关节位置动作的偏移量。

    动作项在初始化时复制了一份默认关节角作为偏移（use_default_offset），不会自动更新，所以要一起改。
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=asset.device)
    joint_ids = asset_cfg.joint_ids
    rows = env_ids if isinstance(joint_ids, slice) else env_ids[:, None]  # 两个索引都是列表时按网格取
    default = asset.data.default_joint_pos.torch  # 与仿真数据共享内存，原地修改即生效
    shifted = default[rows, joint_ids] + sample_uniform(
        *pos_distribution_params, default[rows, joint_ids].shape, device=asset.device
    )
    default[rows, joint_ids] = shifted
    env.action_manager.get_term(action_name)._offset[rows, joint_ids] = shifted
