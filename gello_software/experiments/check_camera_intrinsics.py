"""Print color-stream intrinsics for each configured RealSense camera.

For each camera in the YAML config we:
  1. Open a brief pyrealsense2 pipeline at the configured capture resolution.
  2. Read the native color stream intrinsics (fx, fy, cx, cy, distortion, FOV).
  3. If output_width/output_height differ from capture, compute the
     post-cv2.resize "effective" intrinsics by linear scaling.
  4. Print both side by side.

Run with:
    python experiments/check_camera_intrinsics.py --config configs/yam_left.yaml
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Optional

from omegaconf import OmegaConf
import pyrealsense2 as rs


def _fov_deg(width: int, height: int, fx: float, fy: float) -> tuple[float, float]:
    hfov = 2.0 * math.degrees(math.atan2(width / 2.0, fx))
    vfov = 2.0 * math.degrees(math.atan2(height / 2.0, fy))
    return hfov, vfov


def _describe_device(device_id: str) -> None:
    """Print device model + the supported color stream modes."""
    ctx = rs.context()
    target = None
    for dev in ctx.query_devices():
        if dev.get_info(rs.camera_info.serial_number) == device_id:
            target = dev
            break
    if target is None:
        print(f"  device {device_id} not enumerated by librealsense")
        return
    name = target.get_info(rs.camera_info.name)
    fw = target.get_info(rs.camera_info.firmware_version)
    print(f"  model      : {name}")
    print(f"  firmware   : {fw}")
    # List unique (w,h,fps) color modes.
    sensors = target.query_sensors()
    modes = set()
    for sensor in sensors:
        for sp in sensor.get_stream_profiles():
            try:
                vp = sp.as_video_stream_profile()
            except Exception:
                continue
            if sp.stream_type() != rs.stream.color:
                continue
            modes.add((vp.width(), vp.height(), vp.fps()))
    if modes:
        print(f"  color modes: {sorted(modes, reverse=True)[:12]}")


def _query_intrinsics(
    device_id: str,
    capture_w: int,
    capture_h: int,
    fps: int,
) -> dict:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(device_id)
    config.enable_stream(rs.stream.color, capture_w, capture_h, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    try:
        # Let auto-exposure settle so the first frame doesn't time out.
        for _ in range(5):
            pipeline.wait_for_frames(timeout_ms=2000)
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        return {
            "width": intr.width,
            "height": intr.height,
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.ppx,
            "cy": intr.ppy,
            "model": str(intr.model),
            "coeffs": list(intr.coeffs),
        }
    finally:
        pipeline.stop()


def _scale_intrinsics(
    intr: dict, output_w: int, output_h: int
) -> dict:
    """Linearly scale intrinsics for a cv2.resize from (intr.w, intr.h) to (output_w, output_h).

    Uses the half-pixel-corner convention:
        cx_new = (cx + 0.5) * sx - 0.5
    (so that the optical center stays at the same physical point on the sensor).
    Distortion coefficients are invariant under pure resize.
    """
    sx = output_w / intr["width"]
    sy = output_h / intr["height"]
    return {
        "width": output_w,
        "height": output_h,
        "fx": intr["fx"] * sx,
        "fy": intr["fy"] * sy,
        "cx": (intr["cx"] + 0.5) * sx - 0.5,
        "cy": (intr["cy"] + 0.5) * sy - 0.5,
        "model": intr["model"],
        "coeffs": list(intr["coeffs"]),
    }


def _print_block(label: str, intr: dict, indent: str = "  ") -> None:
    hfov, vfov = _fov_deg(intr["width"], intr["height"], intr["fx"], intr["fy"])
    print(f"{indent}{label}:")
    print(f"{indent}  resolution : {intr['width']} x {intr['height']}")
    print(f"{indent}  fx, fy     : {intr['fx']:.3f}, {intr['fy']:.3f}")
    print(f"{indent}  cx, cy     : {intr['cx']:.3f}, {intr['cy']:.3f}")
    print(f"{indent}  HFOV, VFOV : {hfov:.2f}°, {vfov:.2f}°")
    print(f"{indent}  distortion : {intr['model']}  {intr['coeffs']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to *_left.yaml with sensors.cameras")
    args = ap.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    cameras = cfg["sensors"]["cameras"]

    for name, cam_cfg in cameras.items():
        device_id = cam_cfg["device_id"]
        cw = cam_cfg.get("capture_width", 640)
        ch = cam_cfg.get("capture_height", 360)
        fps = cam_cfg.get("fps", 30)
        ow = cam_cfg.get("output_width")
        oh = cam_cfg.get("output_height")

        print()
        print(f"=== {name}  (serial={device_id}) ===")
        _describe_device(device_id)
        try:
            native = _query_intrinsics(device_id, cw, ch, fps)
        except Exception as e:
            print(f"  FAILED to open at {cw}x{ch}@{fps}: {e}")
            continue

        _print_block(f"native (capture @ {cw}x{ch})", native)

        if ow is not None and oh is not None and (ow, oh) != (cw, ch):
            scaled = _scale_intrinsics(native, ow, oh)
            _print_block(f"after resize -> {ow}x{oh}", scaled)
        else:
            print("  (no resize — output == capture)")

        # Brief pause so device handles release cleanly between cameras.
        time.sleep(0.5)


if __name__ == "__main__":
    main()
