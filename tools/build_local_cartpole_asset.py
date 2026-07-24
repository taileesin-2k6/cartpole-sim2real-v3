from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urljoin


DEFAULT_SOURCE_URL = (
    "http://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/5.1/Isaac/IsaacLab/Robots/Classic/Cartpole/cartpole.usd"
)
DEPENDENCY_PATHS = [
    Path("Props") / "instanceable_meshes.usd",
]
DEFAULT_ISAACSIM_ROOT = Path(os.environ.get("ISAACSIM_ROOT", str(Path.home() / "isaacsim")))

CALIBRATION = {
    "cart_mass_kg": 0.190,
    "cart_length_m": 0.065,
    "cart_width_m": 0.065,
    "cart_height_m": 0.067,
    "cart_body_z_offset_m": 0.02278,
    "cart_pole_pivot_x_m": 0.0345,
    "cart_pole_world_z_m": 0.0427,
    "slider_length_m": 0.020,
    "slider_width_m": 0.440,
    "slider_height_m": 0.020,
    "pole_mass_kg": 0.153,
    "pole_length_tip_m": 0.373,
    "pole_width_m": 0.017,
    "pole_thickness_m": 0.004,
    "pole_insert_depth_m": 0.004,
    "pole_com_length_m": 0.170,
    "pole_ixx_com_tuned_kg_m2": 0.003,
    "pole_iyy_com_tuned_kg_m2": 0.0015,
    "pole_izz_com_tuned_kg_m2": 0.0000039,
    "cart_to_pole_damping": 0.0000022,
    "cart_to_pole_friction": 0.0000005,
    "cart_to_pole_armature": 0.0023,
    "rail_limit_left_m": -0.22,
    "rail_limit_right_m": 0.22,
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def destination_dir() -> Path:
    return repo_root() / "assets" / "cartpole"


def destination_usd() -> Path:
    return destination_dir() / "cartpole.usd"


def destination_metadata() -> Path:
    return destination_dir() / "cartpole.metadata.json"


def configure_usd_python() -> None:
    ext_roots = sorted(DEFAULT_ISAACSIM_ROOT.glob("extscache/omni.usd.libs-*"))
    if not ext_roots:
        raise FileNotFoundError(f"Could not find omni.usd.libs under {DEFAULT_ISAACSIM_ROOT}")

    usd_root = ext_roots[0]
    usd_root_str = str(usd_root)
    usd_bin_str = str(usd_root / "bin")

    if usd_root_str not in sys.path:
        sys.path.insert(0, usd_root_str)
    os.environ["PATH"] = usd_bin_str + os.pathsep + os.environ.get("PATH", "")


def resolve_dependency_source(source: str, relative_path: Path) -> str:
    if source.startswith(("http://", "https://")):
        return urljoin(source, relative_path.as_posix())
    return str(Path(source).expanduser().resolve().parent / relative_path)


def download_file(source: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_destination = destination.with_name(destination.name + ".download")

    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source) as response, temporary_destination.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary_destination.replace(destination)
        return

    source_path = Path(source).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Source USD not found: {source_path}")
    shutil.copy2(source_path, temporary_destination)
    temporary_destination.replace(destination)


def apply_calibration_overrides(dst_usd: Path) -> None:
    configure_usd_python()

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

    main_stage = Usd.Stage.Open(str(dst_usd))
    if main_stage is None:
        raise RuntimeError(f"Could not open stage: {dst_usd}")

    cart_prim = main_stage.GetPrimAtPath("/cartpole/cart")
    pole_prim = main_stage.GetPrimAtPath("/cartpole/pole")
    if not cart_prim or not pole_prim:
        raise RuntimeError("Could not locate /cartpole/cart and /cartpole/pole in cartpole.usd")

    cart_body_z_offset = float(CALIBRATION["cart_body_z_offset_m"])
    cart_pole_world_z = float(CALIBRATION["cart_pole_world_z_m"])
    cart_pole_local_z = cart_pole_world_z - cart_body_z_offset
    cart_xform = UsdGeom.Xformable(cart_prim)
    pole_xform = UsdGeom.Xformable(pole_prim)

    def set_translate(xformable: UsdGeom.Xformable, value: Gf.Vec3d) -> None:
        translate_op = None
        for op in xformable.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                translate_op = op
                break
        if translate_op is None:
            translate_op = xformable.AddTranslateOp()
        translate_op.Set(value)

    set_translate(cart_xform, Gf.Vec3d(0.0, 0.0, cart_body_z_offset))
    cart_prim.GetAttribute("physics:mass").Set(float(CALIBRATION["cart_mass_kg"]))
    cart_prim.GetAttribute("physics:centerOfMass").Set((0.0, 0.0, 0.0))
    pole_prim.GetAttribute("physics:mass").Set(float(CALIBRATION["pole_mass_kg"]))
    pole_prim.GetAttribute("physics:centerOfMass").Set((0.0, 0.0, float(CALIBRATION["pole_com_length_m"])))
    set_translate(
        pole_xform,
        Gf.Vec3d(
            float(CALIBRATION["cart_pole_pivot_x_m"]),
            0.0,
            cart_pole_world_z,
        ),
    )

    slider_joint = main_stage.GetPrimAtPath("/cartpole/slider/slider_to_cart")
    if not slider_joint:
        raise RuntimeError("Could not locate /cartpole/slider/slider_to_cart in cartpole.usd")
    slider_joint.GetAttribute("physics:lowerLimit").Set(float(CALIBRATION["rail_limit_left_m"]))
    slider_joint.GetAttribute("physics:upperLimit").Set(float(CALIBRATION["rail_limit_right_m"]))
    slider_joint.GetAttribute("physics:localPos0").Set((0.0, 0.0, 0.0))
    slider_joint.GetAttribute("physics:localPos1").Set((0.0, 0.0, -cart_body_z_offset))

    cart_to_pole_joint = main_stage.GetPrimAtPath("/cartpole/cart/cart_to_pole")
    if not cart_to_pole_joint:
        raise RuntimeError("Could not locate /cartpole/cart/cart_to_pole in cartpole.usd")
    cart_to_pole_joint.GetAttribute("physics:localPos0").Set(
        (
            float(CALIBRATION["cart_pole_pivot_x_m"]),
            0.0,
            cart_pole_local_z,
        )
    )
    cart_to_pole_joint.GetAttribute("physics:localPos1").Set((0.0, 0.0, 0.0))
    angular_drive = UsdPhysics.DriveAPI.Apply(cart_to_pole_joint, "angular")
    angular_drive.CreateStiffnessAttr(0.0)
    angular_drive.CreateDampingAttr(float(CALIBRATION["cart_to_pole_damping"]))
    angular_drive.CreateMaxForceAttr(1000.0)
    cart_to_pole_joint.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(
        float(CALIBRATION["cart_to_pole_friction"])
    )
    cart_to_pole_joint.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(
        float(CALIBRATION["cart_to_pole_armature"])
    )

    # Inertia values are expected around the COM frame. Use a box approximation
    # aligned with the local axes documented in notes/chinhusd.md.
    cart_x = float(CALIBRATION["cart_length_m"])
    cart_y = float(CALIBRATION["cart_width_m"])
    cart_z = float(CALIBRATION["cart_height_m"])
    cart_mass = float(CALIBRATION["cart_mass_kg"])
    cart_ixx = (cart_mass / 12.0) * (cart_y**2 + cart_z**2)
    cart_iyy = (cart_mass / 12.0) * (cart_x**2 + cart_z**2)
    cart_izz = (cart_mass / 12.0) * (cart_x**2 + cart_y**2)
    cart_prim.GetAttribute("physics:diagonalInertia").Set((cart_ixx, cart_iyy, cart_izz))
    cart_prim.GetAttribute("physics:principalAxes").Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    pole_x = float(CALIBRATION["pole_thickness_m"])
    pole_y = float(CALIBRATION["pole_width_m"])
    pole_z = float(CALIBRATION["pole_length_tip_m"])
    pole_insert_depth = float(CALIBRATION["pole_insert_depth_m"])
    pole_mass = float(CALIBRATION["pole_mass_kg"])
    pole_ixx = float(CALIBRATION["pole_ixx_com_tuned_kg_m2"])
    pole_iyy = float(CALIBRATION["pole_iyy_com_tuned_kg_m2"])
    pole_izz = float(CALIBRATION["pole_izz_com_tuned_kg_m2"])
    pole_prim.GetAttribute("physics:diagonalInertia").Set((pole_ixx, pole_iyy, pole_izz))
    pole_prim.GetAttribute("physics:principalAxes").Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    main_stage.GetRootLayer().Save()

    mesh_stage_path = destination_dir() / "Props" / "instanceable_meshes.usd"
    mesh_stage = Usd.Stage.Open(str(mesh_stage_path))
    if mesh_stage is None:
        raise RuntimeError(f"Could not open mesh stage: {mesh_stage_path}")

    unit_cube_extent = Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])

    mesh_targets = [
        (
            "/cartpole/slider/visuals/mesh_0",
            float(CALIBRATION["slider_length_m"]),
            float(CALIBRATION["slider_width_m"]),
            float(CALIBRATION["slider_height_m"]),
            (0.0, 0.0, 0.0),
        ),
        (
            "/cartpole/slider/collisions/mesh_0",
            float(CALIBRATION["slider_length_m"]),
            float(CALIBRATION["slider_width_m"]),
            float(CALIBRATION["slider_height_m"]),
            (0.0, 0.0, 0.0),
        ),
        (
            "/cartpole/cart/visuals/mesh_0",
            float(CALIBRATION["cart_length_m"]),
            float(CALIBRATION["cart_width_m"]),
            float(CALIBRATION["cart_height_m"]),
            (0.0, 0.0, 0.0),
        ),
        (
            "/cartpole/cart/collisions/mesh_0",
            float(CALIBRATION["cart_length_m"]),
            float(CALIBRATION["cart_width_m"]),
            float(CALIBRATION["cart_height_m"]),
            (0.0, 0.0, 0.0),
        ),
        (
            "/cartpole/pole/visuals/mesh_0",
            float(CALIBRATION["pole_thickness_m"]),
            float(CALIBRATION["pole_width_m"]),
            pole_z,
            (0.0, 0.0, 0.5 * pole_z - pole_insert_depth),
        ),
        (
            "/cartpole/pole/collisions/mesh_0",
            float(CALIBRATION["pole_thickness_m"]),
            float(CALIBRATION["pole_width_m"]),
            pole_z,
            (0.0, 0.0, 0.5 * pole_z - pole_insert_depth),
        ),
    ]

    for mesh_path, target_x, target_y, target_z, target_translate in mesh_targets:
        mesh_prim = mesh_stage.GetPrimAtPath(mesh_path)
        if not mesh_prim:
            raise RuntimeError(f"Could not locate {mesh_path} in instanceable_meshes.usd")

        extent = mesh_prim.GetAttribute("extent").Get()
        scale_attr = mesh_prim.GetAttribute("xformOp:scale")
        translate_attr = mesh_prim.GetAttribute("xformOp:translate")
        if extent is None or scale_attr is None or translate_attr is None:
            raise RuntimeError(f"Missing geometry attributes on {mesh_path}")
        current_translate = translate_attr.Get()

        if target_x <= 0.0 or target_y <= 0.0 or target_z <= 0.0:
            raise RuntimeError(f"Invalid target geometry for {mesh_path}: {(target_x, target_y, target_z)}")

        extent_attr = mesh_prim.GetAttribute("extent")
        extent_attr.Set(unit_cube_extent)

        target_scale_x = float(target_x)
        target_scale_y = float(target_y)
        target_scale_z = float(target_z)

        scale_attr.Set(Gf.Vec3f(target_scale_x, target_scale_y, target_scale_z))
        translate_attr.Set(
            Gf.Vec3f(
                float(target_translate[0]) if target_translate[0] is not None else float(current_translate[0]),
                float(target_translate[1]) if target_translate[1] is not None else float(current_translate[1]),
                float(target_translate[2]) if target_translate[2] is not None else float(current_translate[2]),
            )
        )

    mesh_stage.GetRootLayer().Save()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the repository-local cartpole USD asset.")
    parser.add_argument(
        "--source-usd",
        default=DEFAULT_SOURCE_URL,
        help="HTTP(S) URL or local path for the upstream cartpole USD.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dst_usd = destination_usd()
    dst_meta = destination_metadata()

    try:
        download_file(args.source_usd, dst_usd)
        downloaded_dependencies = []
        for dependency in DEPENDENCY_PATHS:
            dependency_source = resolve_dependency_source(args.source_usd, dependency)
            dependency_destination = destination_dir() / dependency
            download_file(dependency_source, dependency_destination)
            downloaded_dependencies.append(
                {
                    "source": dependency_source,
                    "destination": str(dependency_destination),
                }
            )
        apply_calibration_overrides(dst_usd)
    except Exception as exc:  # pragma: no cover - command-line failure path
        print(f"Failed to build local cartpole asset: {exc}", file=sys.stderr)
        return 1

    metadata = {
        "source_usd": args.source_usd,
        "destination_usd": str(dst_usd),
        "dependencies": downloaded_dependencies,
        "calibration_applied": CALIBRATION,
    }
    dst_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"source_usd={args.source_usd}")
    print(f"destination_usd={dst_usd}")
    for dependency in downloaded_dependencies:
        print(f"dependency_usd={dependency['destination']}")
    print(f"metadata_json={dst_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
