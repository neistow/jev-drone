"""Render publication-ready native high-resolution MuJoCo OpenGL frames of the UGV
(rover_world.xml) and UAV (world.xml, Skydio X2) at 2400x1800 px with embedded 600 DPI metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT / "tmp" / "platform_renders"

W, H = 2400, 1800
DPI = 600  # 2400x1800 @ 600 DPI = 101.6 x 76.2 mm


def save_hi_res(rgb: np.ndarray, out_path: Path, dpi: int = DPI) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(rgb, mode="RGB")
    img.save(out_path, format="PNG", dpi=(dpi, dpi), optimize=True)
    print(
        f"Saved {out_path.name}: {img.size[0]}x{img.size[1]} @ {dpi} DPI "
        f"({out_path.stat().st_size} bytes)"
    )


def render_shot(
    xml_path: Path,
    setup_fn,
    lookat: list[float],
    distance: float,
    azimuth: float,
    elevation: float,
    fovy: float,
    out_path: Path,
    shadow_extent: float | None = None,
) -> None:
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.global_.fovy = fovy
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 8
    if shadow_extent is not None:
        m.stat.extent = shadow_extent
        m.vis.map.zfar = max(m.vis.map.zfar, 180.0 / shadow_extent)
        m.vis.map.znear = 0.01

    d = mujoco.MjData(m)
    setup_fn(m, d)
    mujoco.mj_forward(m, d)

    renderer = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation

    renderer.update_scene(d, camera=cam)
    rgb = renderer.render()
    renderer.close()
    save_hi_res(rgb, out_path)


def setup_ugv_clean(m, d) -> None:
    d.qpos[:3] = [0.0, 0.0, 0.175]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for _ in range(150):
        mujoco.mj_step(m, d)


def setup_ugv_course(m, d) -> None:
    d.qpos[:3] = [2.0, -0.5, 0.175]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.mocap_pos[m.body("rover").mocapid[0]] = [7.4, 0.9, 0.2]
    for _ in range(150):
        mujoco.mj_step(m, d)


def setup_uav_clean(m, d) -> None:
    # Rotate Skydio X2 by 180 deg around Z so its dual-lens nose gimbal faces +X (toward camera)
    # and the twin vertical antennas stand cleanly on the rear-left above the checkerboard floor.
    d.qpos[:3] = [0.0, 0.0, 0.36]
    d.qpos[3:7] = [0.0, 0.0, 0.0, 1.0]
    mujoco.mj_forward(m, d)


def setup_uav_course(m, d) -> None:
    # Exact in-simulation orientation (matches docs/chase.png and docs/climb.png)
    d.qpos[:3] = [2.2, -0.75, 1.45]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.mocap_pos[m.body("rover").mocapid[0]] = [8.2, -0.45, 0.2]
    h = np.sqrt(0.5)
    for i, name in enumerate(("arm0", "arm1")):
        mid = m.body(name).mocapid[0]
        th = i * 1.9
        c, s = np.cos(th / 2), np.sin(th / 2)
        d.mocap_quat[mid] = [c * h, c * h, s * h, s * h]
    mujoco.mj_forward(m, d)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 600 DPI native MuJoCo UAV and UGV platform figures."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for rendered PNGs (default: tmp/platform_renders).",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    # 1. UGV on clean MuJoCo test floor (front-right 3/4 isometric + skybox horizon)
    render_shot(
        ROOT / "rover_world.xml",
        setup_ugv_clean,
        lookat=[0.04, 0.0, 0.24],
        distance=1.82,
        azimuth=138.0,
        elevation=-16.5,
        fovy=36.0,
        out_path=out_dir / "ugv_mujoco_native_floor.png",
        shadow_extent=4.0,
    )

    # 2. UAV (Skydio X2) above clean MuJoCo test floor
    render_shot(
        ROOT / "world.xml",
        setup_uav_clean,
        lookat=[0.0, 0.0, 0.28],
        distance=1.42,
        azimuth=138.0,
        elevation=-16.5,
        fovy=36.0,
        out_path=out_dir / "uav_mujoco_native_floor.png",
        shadow_extent=4.0,
    )

    # 3. UGV on the real MuJoCo obstacle course (no HUD)
    render_shot(
        ROOT / "rover_world.xml",
        setup_ugv_course,
        lookat=[2.45, -0.15, 0.36],
        distance=1.98,
        azimuth=30.0,
        elevation=-14.0,
        fovy=46.0,
        out_path=out_dir / "ugv_mujoco_native_course.png",
    )

    # 4. UAV on the real MuJoCo obstacle course (no HUD)
    render_shot(
        ROOT / "world.xml",
        setup_uav_course,
        lookat=[2.65, -0.55, 1.40],
        distance=1.42,
        azimuth=14.0,
        elevation=-13.0,
        fovy=46.0,
        out_path=out_dir / "uav_mujoco_native_course.png",
    )


if __name__ == "__main__":
    main()
