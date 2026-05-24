"""Rerun visualizer for YAM bimanual eval.

Logs:
  * Camera feeds (left/front/right) as RGB images.
  * Joint state (observed) and joint command (sent) as per-DOF scalars.
  * 3D URDF view of both arms with FK-driven link transforms.
  * Predicted action chunk (full policy horizon) on a separate timeline.

Usage::

    viz = YamRerunVisualizer(urdf_path="../i2rt/i2rt/robot_models/yam/yam.urdf",
                             bimanual=True)
    viz.log_predicted_chunk(actions, t_inference)
    viz.log_obs(obs, t_step)
    viz.log_command(target_joints, t_step)
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import rerun as rr

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
ARM_DOF = 6              # arm joints per side
GRIP_DOF = 1             # gripper scalar per side
SIDE_DOF = ARM_DOF + GRIP_DOF


def _package_handler(mesh_dir: str):
    """Resolve URDF ``package://...`` mesh URIs against ``mesh_dir``."""
    def _resolve(fname: str) -> str:
        if fname.startswith("package://"):
            return os.path.join(mesh_dir, fname[len("package://"):])
        return fname
    return _resolve


def _split_bimanual(vec: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Split a 14-d bimanual vector into (L_arm, L_grip, R_arm, R_grip)."""
    return (
        vec[:ARM_DOF],
        float(vec[ARM_DOF]),
        vec[SIDE_DOF:SIDE_DOF + ARM_DOF],
        float(vec[SIDE_DOF + ARM_DOF]),
    )


def _split_single(vec: np.ndarray) -> tuple[np.ndarray, float]:
    return vec[:ARM_DOF], float(vec[ARM_DOF])


class YamRerunVisualizer:
    def __init__(
        self,
        urdf_path: str,
        bimanual: bool,
        left_base_xyz: Sequence[float] = (0.0, 0.3, 0.0),
        right_base_xyz: Sequence[float] = (0.0, -0.3, 0.0),
        spawn: bool = True,
        application_id: str = "yam_molmoact_eval",
    ) -> None:
        # Import yourdfpy lazily so the module is importable on machines without it.
        from yourdfpy import URDF

        self.bimanual = bimanual
        self.urdf_path = os.path.abspath(urdf_path)
        mesh_dir = os.path.dirname(self.urdf_path)
        self._urdf = URDF.load(
            self.urdf_path,
            filename_handler=_package_handler(mesh_dir),
            load_meshes=True,
            build_scene_graph=True,
        )
        self._link_names = [link.name for link in self._urdf.robot.links]
        self._base_link = self._urdf.base_link

        # Cache visual mesh per link (link_name -> trimesh.Trimesh or None).
        # The URDF's scene.geometry is keyed by filename (e.g. "link_1_visual.stl");
        # we map link -> its mesh by reading the link's visual.geometry.mesh.filename.
        self._link_meshes: dict[str, "trimesh.Trimesh | None"] = {}
        for link in self._urdf.robot.links:
            mesh = None
            for visual in link.visuals or []:
                geom = visual.geometry
                if geom is not None and geom.mesh is not None:
                    key = os.path.basename(geom.mesh.filename)
                    mesh = self._urdf.scene.geometry.get(key)
                    if mesh is not None:
                        break
            self._link_meshes[link.name] = mesh

        rr.init(application_id, spawn=spawn)

        self._sides = ("left", "right") if bimanual else ("left",)
        self._base_xyz = {"left": tuple(left_base_xyz), "right": tuple(right_base_xyz)}

        self._log_static()

    # ------------------------------------------------------------------ static

    def _log_static(self) -> None:
        """Log per-side base transforms and per-link mesh assets (once)."""
        rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

        # Plot styling for joint scalars: state vs command per side.
        for side in self._sides:
            for j in JOINT_NAMES:
                rr.log(
                    f"/joints/{side}/{j}/state",
                    rr.SeriesLines(names=f"{side} {j} state", widths=2.0),
                    static=True,
                )
                rr.log(
                    f"/joints/{side}/{j}/command",
                    rr.SeriesLines(names=f"{side} {j} command", widths=2.0),
                    static=True,
                )
            rr.log(
                f"/joints/{side}/gripper/state",
                rr.SeriesLines(names=f"{side} gripper state", widths=2.0),
                static=True,
            )
            rr.log(
                f"/joints/{side}/gripper/command",
                rr.SeriesLines(names=f"{side} gripper command", widths=2.0),
                static=True,
            )

        # Fixed base transforms for each arm.
        for side in self._sides:
            xyz = self._base_xyz[side]
            rr.log(
                f"/world/{side}",
                rr.Transform3D(translation=list(xyz)),
                static=True,
            )

        # Static meshes: log each visual mesh once at its link entity path.
        # FK ticks update only the per-link Transform3D, not the mesh data.
        for side in self._sides:
            for link_name in self._link_names:
                mesh = self._link_meshes.get(link_name)
                if mesh is None:
                    continue
                rr.log(
                    f"/world/{side}/{link_name}/mesh",
                    rr.Mesh3D(
                        vertex_positions=np.asarray(mesh.vertices, dtype=np.float32),
                        triangle_indices=np.asarray(mesh.faces, dtype=np.uint32),
                    ),
                    static=True,
                )

    # ---------------------------------------------------------------- helpers

    def _fk_log(self, side: str, arm_joints: np.ndarray) -> None:
        """Run FK for one arm with arm_joints (6,) and log link transforms."""
        cfg = {name: float(q) for name, q in zip(JOINT_NAMES, arm_joints)}
        # yourdfpy's update_cfg accepts dicts keyed by joint name.
        self._urdf.update_cfg(cfg)
        for link_name in self._link_names:
            T = self._urdf.get_transform(link_name, frame_from=self._base_link)
            rr.log(
                f"/world/{side}/{link_name}",
                rr.Transform3D(mat3x3=T[:3, :3], translation=T[:3, 3]),
            )

    # -------------------------------------------------------------- log calls

    def log_obs(self, obs: dict, t_step: int) -> None:
        rr.set_time_sequence("env_step", t_step)

        # Cameras.
        for cam_key, entity in (
            ("left_camera_rgb", "/cameras/left"),
            ("front_camera_rgb", "/cameras/front"),
            ("right_camera_rgb", "/cameras/right"),
        ):
            img = obs.get(cam_key)
            if img is not None:
                rr.log(entity, rr.Image(img))

        # Joint state scalars + FK transforms.
        jp = np.asarray(obs["joint_positions"], dtype=np.float64)
        if self.bimanual:
            l_arm, l_grip, r_arm, r_grip = _split_bimanual(jp)
            self._log_joint_scalars("left", l_arm, l_grip, kind="state")
            self._log_joint_scalars("right", r_arm, r_grip, kind="state")
            self._fk_log("left", l_arm)
            self._fk_log("right", r_arm)
        else:
            arm, grip = _split_single(jp)
            self._log_joint_scalars("left", arm, grip, kind="state")
            self._fk_log("left", arm)

    def log_command(self, target_joints: np.ndarray, t_step: int) -> None:
        rr.set_time_sequence("env_step", t_step)
        tj = np.asarray(target_joints, dtype=np.float64)
        if self.bimanual:
            l_arm, l_grip, r_arm, r_grip = _split_bimanual(tj)
            self._log_joint_scalars("left", l_arm, l_grip, kind="command")
            self._log_joint_scalars("right", r_arm, r_grip, kind="command")
        else:
            arm, grip = _split_single(tj)
            self._log_joint_scalars("left", arm, grip, kind="command")

    def log_predicted_chunk(self, actions: np.ndarray, t_inference: int) -> None:
        """Log the full predicted horizon as a time series under timeline ``horizon``.

        ``actions`` has shape (H, D) where D is 14 (bimanual) or 7 (single).
        We log each horizon step h on the ``horizon`` timeline, so you can scrub
        the predicted future. The ``inference`` timeline tags which policy call
        the chunk came from.
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2:
            return
        H = actions.shape[0]
        for h in range(H):
            rr.set_time_sequence("inference", t_inference)
            rr.set_time_sequence("horizon", h)
            row = actions[h]
            if self.bimanual:
                l_arm, l_grip, r_arm, r_grip = _split_bimanual(row)
                self._log_joint_scalars("left", l_arm, l_grip, kind="predicted")
                self._log_joint_scalars("right", r_arm, r_grip, kind="predicted")
            else:
                arm, grip = _split_single(row)
                self._log_joint_scalars("left", arm, grip, kind="predicted")

    # -------------------------------------------------------------- internals

    def _log_joint_scalars(
        self,
        side: str,
        arm_joints: np.ndarray,
        gripper: float,
        kind: str,
    ) -> None:
        for j_name, val in zip(JOINT_NAMES, arm_joints):
            rr.log(f"/joints/{side}/{j_name}/{kind}", rr.Scalars(float(val)))
        rr.log(f"/joints/{side}/gripper/{kind}", rr.Scalars(float(gripper)))
