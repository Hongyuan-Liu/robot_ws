# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "newton==1.6.1",
#     "mujoco~=3.12.0",
#     "mujoco-warp~=3.12.0",
#     "usd-core>=25.5,<26.9",
#     "newton-usd-schemas>=0.5.0",
#     "scipy>=1.11",  # Newton 计算凸包
# ]
# ///
"""把机器人 USD 转成 sim2sim 可用的 MJCF：用 Newton 读 USD，再由 Newton 的 MuJoCo 求解器写出 MJCF。

Isaac Lab 3.0 用 Newton + MuJoCo-Warp 训练时，USD 也是经同一条路径变成 MuJoCo 模型，所以转出的
连杆质量、惯量、关节、碰撞形状与训练一致（不含训练配置在 Python 里覆盖的转子惯量、力矩上限等，
那些由部署配置 deploy_config.yaml 提供）。转换后再做三处整理：
- 名称：Newton 用 USD 路径命名（如 _robot_joints_left_knee_joint），改回最后一段（left_knee_joint）；
- 执行器：USD 里的位置伺服换成每个关节一个力矩电机 <motor>，sim2sim 用显式 PD 计算力矩；
- 场景：加地面、灯光和天空盒，与宇树 MJCF 相同。

Newton 1.6 依赖 MuJoCo 3.12，与 sim2sim 的 MuJoCo 4.x 不兼容，所以本文件不属于 sim2sim 的环境，
由 uv 按文件头的依赖在独立的缓存环境中运行。只用 CPU。本文件不导入 sim2sim 的其他代码，可以单独复制使用。

用法：
    scripts/usd2mjcf.sh <机器人.usd> <输出.xml>        # 在 projects/sim2sim 下
    uv run --script usd2mjcf.py <机器人.usd> <输出.xml> # 单独复制到其他地方时
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("usd", type=Path, help="机器人 USD 文件。")
    parser.add_argument("output", type=Path, help="输出的 MJCF 文件；网格写到同目录的 meshes/ 下。")
    return parser.parse_args()


def export_with_newton(usd: Path, xml: Path) -> dict[str, str]:
    """Newton 读 USD 并写出 MJCF；返回 MJCF 中的名称 → USD 路径最后一段。"""
    # 只用 CPU：PyPI 的 Warp 是 CUDA 13 构建，不支持较老的显卡（如 Pascal），转换也不需要 GPU。
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import newton
    import warp as wp

    wp.config.quiet = True
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(usd))
    model = builder.finalize(device="cpu")
    newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, save_to_mjcf=str(xml), skip_visual_only_geoms=False)
    labels = [*model.body_label, *model.joint_label]
    return {re.sub(r"\W", "_", label): label.rsplit("/", 1)[-1] for label in labels}


def tidy(xml: Path, names: dict[str, str]):
    """整理 Newton 写出的 MJCF：恢复名称、执行器换成力矩电机、加入场景。"""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(xml))
    spec.modelname = "robot"
    for element in (*spec.bodies, *spec.joints):
        element.name = names.get(element.name, element.name)
    for pair in spec.excludes:  # 不检测碰撞的连杆对，按连杆名引用
        pair.bodyname1, pair.bodyname2 = (names.get(n, n) for n in (pair.bodyname1, pair.bodyname2))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for joint in spec.joints:
        if joint.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)

    # 场景与宇树 MJCF 相同：棋盘格地面、顶部平行光、黑色天空。
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0, 0, 0], rgb2=[0, 0, 0], width=512, height=3072)
    spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8], width=300, height=300)
    material = spec.add_material(name="groundplane", texuniform=True, texrepeat=[5, 5], reflectance=0.2)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    spec.worldbody.add_light(pos=[1, 0, 3.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="groundplane")
    spec.compile()  # 检查整理后的模型能编译
    return spec


def save_meshes(spec, output: Path) -> None:
    """把内嵌的网格改存为输出目录下 meshes/ 中的二进制 STL，MJCF 只引用文件名。"""
    import numpy as np

    mesh_dir = output.parent / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    spec.modelfiledir, spec.meshdir = str(output.parent), "meshes"  # 网格路径相对输出文件解析
    for index, mesh in enumerate(spec.meshes):
        vertices = np.asarray(mesh.uservert, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(mesh.userface, dtype=np.int64).reshape(-1, 3)
        if len(faces) == 0:  # 只有顶点的凸包网格，保持内嵌
            continue
        name = f"{output.stem}_{index:03d}.stl"
        triangles = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        triangles["v"] = vertices[faces]  # 法线留 0，MuJoCo 加载时自行计算
        with open(mesh_dir / name, "wb") as f:
            f.write(b"\0" * 80 + np.uint32(len(faces)).tobytes() + triangles.tobytes())
        mesh.file, mesh.uservert, mesh.userface = name, [], []


def main() -> None:
    args = parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "newton.xml"
        names = export_with_newton(args.usd.resolve(), raw)
        spec = tidy(raw, names)
    output = args.output.resolve()
    save_meshes(spec, output)
    output.write_text(spec.to_xml())
    print(f"[usd2mjcf] 已写入 {output}")


if __name__ == "__main__":
    main()
