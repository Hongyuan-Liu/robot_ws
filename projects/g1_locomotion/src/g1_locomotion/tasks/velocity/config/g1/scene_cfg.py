"""场景：无限平面、G1、接触传感器和光照。"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from g1_locomotion.assets.g1 import G1_CFG


@configclass
class FlatSceneCfg(InteractiveSceneCfg):
    # MuJoCo 不能编译零厚度的平面网格，所以用无限平面，不用 v1.0 的地形生成器。
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        # 地面摩擦设为 0：Newton 接触时取双方摩擦系数的较大值，且不读取 friction_combine_mode。
        # 这样实际摩擦等于机器人一侧的随机值，与 PhysX 下“机器人 × 地面 1.0”一致；
        # 地面若为 1.0，实际摩擦恒为 1.0，摩擦随机化就失效了。
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.0, dynamic_friction=0.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25)),
        debug_vis=False,
    )

    robot: ArticulationCfg = G1_CFG

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",  # Robot 下一层的各个刚体
        history_length=3,
        track_air_time=True,
        update_period=0.005,  # 每个物理步更新
    )

    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))
