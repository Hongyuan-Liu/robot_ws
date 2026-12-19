"""物理后端：Newton + MuJoCo-Warp，训练和演示共用。

与 g1_locomotion 相同（取自 Isaac Lab 3.0 官方速度任务的 newton_mjwarp 预设），njmax、nconmax 按本任务实测。
写成子类而不是常量加 clone()：官方 clone() 复制 NewtonCfg 实例时会报 class_type 不能手动设置。
"""

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

# MuJoCo-Warp 给每个环境预分配的约束行数和接触数上限（接触数按全部环境合计成一个池），超出部分会被丢弃。
# 本任务实测（4096 个环境、随机动作、只保留超时终止、400 步）：每个环境最多 72 行约束、55 个接触，
# 99.9% 的环境不超过 60 行、49 个接触；接触池中位数用量为每环境 32 个。
NJMAX = 128
NCONMAX = 64


@configclass
class MimicPhysicsCfg(NewtonCfg):
    solver_cfg: MJWarpSolverCfg = MJWarpSolverCfg(
        njmax=NJMAX,
        nconmax=NCONMAX,
        cone="pyramidal",
        impratio=1.0,
        integrator="implicitfast",
        # 用 Newton 的碰撞检测：MuJoCo 自带碰撞的 CCD 核形参超过 4 KB，在 Pascal（sm_61）上无法编译。
        use_mujoco_contacts=False,
    )
    collision_cfg: NewtonCollisionPipelineCfg = NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000)
    num_substeps: int = 2  # 每个物理步 0.005 s 分 2 个子步
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0)
