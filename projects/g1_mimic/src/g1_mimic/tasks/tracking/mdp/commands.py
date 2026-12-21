"""BeyondMimic 动作跟踪命令（Isaac Lab 3.0 版）。

以课程的 bymic_commands_isaaclab_todo.py（Isaac Lab 2.x 接口）为底本，只改与 3.0 接口有关的地方：

- 动作文件：四元数为 xyzw；记有 joint_names / body_names，加载时与机器人核对顺序（Newton 与 PhysX 的顺序不同）。
- 读取机器人数据：3.0 的 ``robot.data.*`` 返回 ProxyArray，用 ``.torch`` 取张量。
- 写入状态：用 ``write_root_pose_to_sim_index`` 等 ``_index`` 接口（``write_*_state_to_sim`` 已弃用）。
- 单位四元数的 w 在 xyzw 的第 3 位。

``_adaptive_sampling`` 和 ``_update_command`` 与提交的作业文件逐字相同（tests/test_commands.py 检查）。
这两个函数只用到上面这些属性和四元数工具函数，不直接接触仿真器接口和四元数分量顺序，所以两个版本通用。
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _check_names(kind: str, motion: list[str], robot: list[str], motion_file: str) -> None:
    """动作文件与机器人的名字列表必须逐项相同，否则指出第一个不同的位置。"""
    if motion == robot:
        return
    for i, (a, b) in enumerate(zip(motion, robot, strict=False)):
        if a != b:
            raise ValueError(f"{motion_file} 的{kind}顺序与机器人不一致：第 {i} 个是 {a}，机器人是 {b}。")
    raise ValueError(f"{motion_file} 有 {len(motion)} 个{kind}，机器人有 {len(robot)} 个。")


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        body_indexes: Sequence[int],
        device: str,
        joint_names: Sequence[str],
        body_names: Sequence[str],
    ):
        if not os.path.isfile(motion_file):
            raise FileNotFoundError(f"动作文件不存在：{motion_file}。先用 scripts/csv_to_npz.sh 从 csv 生成。")
        data = np.load(motion_file)
        # 动作文件按仿真器里机器人的关节、刚体顺序存储，下面按索引取用，所以顺序必须与机器人一致。
        _check_names("关节", list(data["joint_names"]), list(joint_names), motion_file)
        _check_names("刚体", list(data["body_names"]), list(body_names), motion_file)
        self.fps = data["fps"]
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        self.motion = MotionLoader(
            self.cfg.motion_file,
            self.body_indexes,
            device=self.device,
            joint_names=self.robot.joint_names,
            body_names=self.robot.body_names,
        )
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0  # xyzw 单位四元数

        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
            device=self.device,
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel.torch

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w.torch[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w.torch[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w.torch[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w.torch[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w.torch[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        """自适应采样：为即将重置的环境挑选新的动作起始帧，最近失败多的时间段被选中的概率更高。

        符号：N = num_envs，M = len(env_ids)，B = bin_count（动作按时间均分成 B 段，每段约 1 s）。
        """
        # 1. 这批重置环境里，哪些是"失败"重置（触发了终止条件），而不是正常超时。
        #    terminated 形状 (N,)，布尔；取子集后 episode_failed 形状 (M,)。
        episode_failed = self._env.termination_manager.terminated[env_ids]

        # 2. 每个环境当前所在的帧号映射到时间段编号：帧号按比例缩放到 [0, B)。
        #    整数除法向下取整；帧号可能刚好越过最后一帧（time_step_total），所以再夹到 [0, B-1]。
        #    current_bin_index 形状 (N,)，long。
        current_bin_index = torch.clamp(
            (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1),
            0,
            self.bin_count - 1,
        )

        # 3. 统计本轮各时间段的失败次数：取出失败环境所在的段号，bincount 计数。
        #    minlength 保证结果长度恰为 B，没有失败的段计 0。写入 (B,) 的临时计数，
        #    由 _update_command 并入滑动平均后清零。
        fail_bins = current_bin_index[env_ids][episode_failed]
        self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # 4. 基础概率：历史失败次数（滑动平均）加一个均匀项，保证每段都有被采到的机会，
        #    不会因为某段一直没失败就永远不练。形状 (B,)。
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)

        # 5. 平滑：用指数衰减核 kernel[i] = λ^i（已归一化）做一维卷积。右侧补零后卷积，
        #    第 k 段的结果 = Σ_i kernel[i] · p[k+i]，即把后面几段的失败"提前"分摊到前面：
        #    机器人在第 k+i 段摔倒，往往是前几段就开始偏离，从更早处开始练更有效。
        #    conv1d 要求 (batch, channel, length) 形状，所以先 view 成 (1, 1, B)，最后还原成 (B,)。
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.view(1, 1, -1),
            (0, self.cfg.adaptive_kernel_size - 1),  # 只在右侧补 kernel_size-1 个 0，输出长度仍为 B
            mode="constant",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        # 6. 归一化成概率分布：非负且总和为 1。
        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

        # 7. 按概率为 M 个环境各抽一个时间段（有放回，多个环境可以抽到同一段）。形状 (M,)。
        sampled_bins = torch.multinomial(sampling_probabilities, len(env_ids), replacement=True)

        # 8. 段号转回帧号：段内再加 [0, 1) 的均匀偏移，换算到 [0, time_step_total-1]。
        #    (bin + u) / B ∈ [0, 1)，乘 (T-1) 后向下取整，帧号不会越界。
        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()

        # 9. 采样分布的监控指标（所有环境写同一个值，日志里取平均即为该值）：
        #    - 归一化熵 H / log(B)：1 表示均匀采样，越小表示越集中在少数几段；
        #    - 最大概率 pmax 及其所在段 imax（除以 B 归一化到 [0, 1)，表示在动作中的相对位置）。
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else torch.ones_like(H)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _sample_start_frames(self, env_ids: torch.Tensor):
        """挑起始帧：训练用自适应采样；演示和评估（start_from_first_frame）从第 0 帧开始。"""
        self._adaptive_sampling(env_ids)
        if self.cfg.start_from_first_frame:
            self.time_steps[env_ids] = 0

    def _resample_command(self, env_ids: Sequence[int] | slice):
        # 3.0 全部重置时传入 slice(None)；转成索引张量，下面的函数按张量索引处理。
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        self._sample_start_frames(env_ids)

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids],
            soft_joint_pos_limits[:, :, 0],
            soft_joint_pos_limits[:, :, 1],
        )
        self.robot.write_joint_position_to_sim_index(position=joint_pos[env_ids], env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_pose_to_sim_index(
            root_pose=torch.cat([root_pos[env_ids], root_ori[env_ids]], dim=-1), env_ids=env_ids
        )
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=torch.cat([root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1), env_ids=env_ids
        )

    def _update_command(self):
        """每个控制步调用一次：参考动作前进一帧，并把参考身体位姿对齐到机器人当前的位置和朝向。

        符号：N = num_envs，K = len(cfg.body_names)（参与跟踪的刚体数）。
        """
        # 1. 所有环境的参考动作前进一帧。time_steps 形状 (N,)。
        self.time_steps += 1

        # 2. 播放到结尾的环境重新采样起始帧（并把机器人状态写成新起点的参考状态）。
        env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        self._resample_command(env_ids)

        # 3. 把锚点（躯干）的位姿复制 K 份，与每个刚体一一对应，便于后面逐刚体计算。
        #    参考锚点 anchor_*，机器人锚点 robot_anchor_*；位置 (N, K, 3)，四元数 (N, K, 4)。
        body_count = len(self.cfg.body_names)
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, body_count, 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, body_count, 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, body_count, 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, body_count, 1)

        # 4. 平移对齐：水平位置 (x, y) 跟随机器人当前锚点，高度 z 用参考动作的。
        #    这样机器人走偏了也不会被要求"瞬移"回原处，但高度（蹲、跳）仍要跟上参考。
        delta_pos_w = robot_anchor_pos_w_repeat.clone()  # clone：不改动机器人数据本身
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]

        # 5. 朝向对齐，只保留绕竖直轴的转角 yaw：q_robot ⊗ q_ref⁻¹ 是从参考锚点姿态转到机器人锚点姿态的旋转，
        #    yaw_quat 去掉其中的俯仰和横滚。俯仰、横滚仍要求跟参考一致，只有面朝哪个方向跟随机器人。
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        # 6. 目标刚体位姿：先把每个参考刚体表示成相对参考锚点的偏移，再用 delta_ori_w 旋转、
        #    平移到 delta_pos_w 处。结果写入 *_relative_w，原始动作数据 self.motion 不变。
        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        # 7. 失败历史的指数滑动平均：本轮计数（_adaptive_sampling 写入）占 alpha，历史占 1-alpha。
        #    alpha 很小（默认 0.001），采样分布缓慢变化，不会被个别回合带偏。形状 (B,)。
        self.bin_failed_count = (
            self.cfg.adaptive_alpha * self._current_bin_failed + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
        )

        # 8. 清空本轮临时计数，下一轮重新统计。
        self._current_bin_failed.zero_()

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)
            else:
                return

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str = MISSING
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)

    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    start_from_first_frame: bool = False
    """为 True 时每次重置都从第 0 帧开始（演示和评估用）；训练保持 False，起点由自适应采样决定。"""

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
