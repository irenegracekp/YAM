"""Meta Quest 3 -> bimanual YAM teleop agent.

One ``QuestYamAgent`` instance per side ('l' or 'r').  Wrap a pair with
``gello.agents.agent.BimanualAgent`` for bimanual control.

Control model
-------------
* The controller's trigger is a *clutch*. While held, controller motion (in the
  Quest tracking frame) is mapped to robot end-effector motion in the YAM base
  frame, with the reference pose captured at the rising edge so there is never
  a snap when engaging.
* Side grip drives the gripper (analog 0..1), clipped to ``gripper_clip_max``
  to avoid the linear-3507 endstop.
* Trigger released => freeze (return current joint state).

The agent satisfies ``gello.agents.agent.Agent`` so it drops into the existing
``launch_yaml.py`` / ``launch_yaml_collect_data.py`` pipeline by swapping the
``agent._target_`` in the per-side YAML config.
"""

from __future__ import annotations

import subprocess
import threading
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np

from gello.agents.agent import Agent
from i2rt.robots.kinematics import Kinematics
from i2rt.robots.utils import GripperType
from oculus_reader import OculusReader


_reader_lock = threading.Lock()
_shared_reader: Optional[OculusReader] = None


def _force_stop_teleop_apk(ip_address: Optional[str]) -> None:
    target = f"{ip_address}:5555" if ip_address else None
    cmd = ["adb"]
    if target:
        cmd += ["-s", target]
    cmd += ["shell", "am", "force-stop", "com.rail.oculus.teleop"]
    try:
        subprocess.run(cmd, check=False, capture_output=True, timeout=5)
    except Exception:
        pass  # adb missing / device gone — OculusReader will surface a clearer error next


def _get_shared_reader(ip_address: Optional[str]) -> OculusReader:
    """Both side-agents share one OculusReader (one logcat thread, one APK).

    Force-stop the APK before launching so OculusReader's ``am start`` produces
    a fresh foregrounded activity rather than attaching to a stale background
    instance (a known quirk of the rail-berkeley/jborbik teleop APK).
    """
    global _shared_reader
    with _reader_lock:
        if _shared_reader is None:
            _force_stop_teleop_apk(ip_address)
            _shared_reader = OculusReader(ip_address=ip_address)
        return _shared_reader


# Default mapping of Quest tracking frame to YAM base frame.
# Quest (WebXR/OpenXR-ish):  +X = operator's right, +Y = up, +Z = TOWARD operator.
# YAM base:                  +X = forward (away from base), +Y = robot's left, +Z = up.
# Operator stands behind robot facing the same direction:
#   X_yam = -Z_quest  (operator pushes forward -> Quest -Z -> YAM +X)
#   Y_yam = -X_quest  (operator moves right -> Quest +X -> YAM -Y, robot's right)
#   Z_yam = +Y_quest  (operator moves up -> Quest +Y -> YAM +Z)
DEFAULT_QUEST_TO_YAM = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
)


class QuestYamAgent(Agent):
    def __init__(
        self,
        which_hand: str,
        ip_address: Optional[str] = None,
        gripper_type: str = "no_gripper",
        site_name: str = "grasp_site",
        pos_scale: float = 1.0,
        max_joint_step: float = 0.05,
        workspace_box: Optional[Dict[str, Tuple[float, float]]] = None,
        gripper_clip_max: float = 0.95,
        quest_to_yam: Optional[np.ndarray] = None,
        track_orientation: bool = False,
        verbose: bool = False,
    ) -> None:
        assert which_hand in ("l", "r"), f"which_hand must be 'l' or 'r', got {which_hand!r}"

        self.which_hand = which_hand
        self.verbose = verbose
        self.pos_scale = float(pos_scale)
        self.max_joint_step = float(max_joint_step)
        self.gripper_clip_max = float(gripper_clip_max)
        self.track_orientation = bool(track_orientation)
        self.q2y = np.asarray(
            quest_to_yam if quest_to_yam is not None else DEFAULT_QUEST_TO_YAM,
            dtype=float,
        )
        assert self.q2y.shape == (3, 3), "quest_to_yam must be 3x3"

        self.workspace_box = workspace_box or {
            "x": (0.10, 0.65),
            "y": (-0.45, 0.45),
            "z": (0.02, 0.60),
        }

        xml_path = GripperType.from_string_name(gripper_type).get_xml_path()
        self.kin = Kinematics(xml_path, site_name)
        self.site_name = site_name

        # Independent mujoco model/data used ONLY for the reference FK at
        # clutch-engage time.  Keeps the reference clean of any state mink may
        # have integrated into self.kin during a previous IK loop.
        self._fk_model = mujoco.MjModel.from_xml_path(xml_path)
        self._fk_data = mujoco.MjData(self._fk_model)
        self._site_id = mujoco.mj_name2id(
            self._fk_model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        assert self._site_id >= 0, f"site '{site_name}' not in MJCF"

        self.reader = _get_shared_reader(ip_address)

        if which_hand == "l":
            self._pose_key = "l"
            self._trig_key = "leftTrig"
            self._grip_key = "leftGrip"
        else:
            self._pose_key = "r"
            self._trig_key = "rightTrig"
            self._grip_key = "rightGrip"

        self._control_active: bool = False
        self._quest_ref_pose: Optional[np.ndarray] = None
        self._robot_ee_ref: Optional[np.ndarray] = None
        self._last_good_q: Optional[np.ndarray] = None

    def _read_buttons(self, buttons: Dict[str, Any], key: str) -> float:
        val = buttons.get(key, (0.0,))
        if isinstance(val, tuple):
            return float(val[0])
        return float(val)

    def _clip_pos(self, pos: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.clip(pos[0], *self.workspace_box["x"]),
                np.clip(pos[1], *self.workspace_box["y"]),
                np.clip(pos[2], *self.workspace_box["z"]),
            ]
        )

    def _clean_fk(self, q: np.ndarray) -> np.ndarray:
        self._fk_data.qpos[:6] = q
        mujoco.mj_kinematics(self._fk_model, self._fk_data)
        T = np.eye(4)
        T[:3, :3] = self._fk_data.site_xmat[self._site_id].reshape(3, 3)
        T[:3, 3] = self._fk_data.site_xpos[self._site_id]
        return T

    def _slew(self, q_target: np.ndarray, q_now: np.ndarray) -> np.ndarray:
        dq = q_target - q_now
        max_abs = float(np.abs(dq).max()) if dq.size else 0.0
        if max_abs > self.max_joint_step:
            dq = dq * (self.max_joint_step / max_abs)
        return q_now + dq

    def act(self, obs: Dict[str, Any]) -> np.ndarray:
        q_full = np.asarray(obs["joint_positions"], dtype=float).copy()
        assert q_full.shape == (7,), f"Expected 7-DoF obs, got {q_full.shape}"
        q_arm = q_full[:6]
        q_gripper_now = float(q_full[6])

        if self._last_good_q is None:
            self._last_good_q = q_arm.copy()

        transforms, buttons = self.reader.get_transformations_and_buttons()

        if not transforms or self._pose_key not in transforms or not buttons:
            return np.concatenate([q_arm, [q_gripper_now]])

        gripper_cmd = float(
            np.clip(self._read_buttons(buttons, self._grip_key), 0.0, self.gripper_clip_max)
        )
        clutch_held = self._read_buttons(buttons, self._trig_key) > 0.5

        if not clutch_held:
            if self._control_active and self.verbose:
                print(f"[{self.which_hand}] clutch released")
            self._control_active = False
            self._quest_ref_pose = None
            self._robot_ee_ref = None
            return np.concatenate([q_arm, [gripper_cmd]])

        if not self._control_active:
            self._quest_ref_pose = transforms[self._pose_key].copy()
            self._robot_ee_ref = self._clean_fk(q_arm).copy()
            self._control_active = True
            self._last_good_q = q_arm.copy()
            if self.verbose:
                ee_xyz = self._robot_ee_ref[:3, 3]
                print(f"[{self.which_hand}] clutch engaged, EE ref @ {ee_xyz}")
            return np.concatenate([q_arm, [gripper_cmd]])

        quest_now = transforms[self._pose_key]
        delta_pos_q = quest_now[:3, 3] - self._quest_ref_pose[:3, 3]
        delta_rot_q = quest_now[:3, :3] @ self._quest_ref_pose[:3, :3].T

        delta_pos_y = self.q2y @ delta_pos_q * self.pos_scale

        target_pos = self._robot_ee_ref[:3, 3] + delta_pos_y
        target_pos = self._clip_pos(target_pos)

        if self.track_orientation:
            delta_rot_y = self.q2y @ delta_rot_q @ self.q2y.T
            target_rot = delta_rot_y @ self._robot_ee_ref[:3, :3]
        else:
            target_rot = self._robot_ee_ref[:3, :3]

        target_T = np.eye(4)
        target_T[:3, :3] = target_rot
        target_T[:3, 3] = target_pos

        # Loosened thresholds: 5 mm position, ~11 deg orientation.  We always
        # apply the result via the slew limit; the `ok` flag is only used to
        # detect catastrophic divergence (sanity-check via FK below).
        _, q_ik = self.kin.ik(
            target_T,
            self.site_name,
            init_q=q_arm,
            pos_threshold=5e-3,
            ori_threshold=2e-1,
        )
        q_ik = np.asarray(q_ik)[:6]

        # Reject IK results whose FK falls absurdly far from the target -- that
        # is the actual "IK miss" signal, not mink's strict convergence flag.
        ee_after = self._clean_fk(q_ik)[:3, 3]
        pos_err = float(np.linalg.norm(ee_after - target_pos))
        if pos_err > 0.05:  # 5 cm
            if self.verbose:
                print(
                    f"[{self.which_hand}] IK miss "
                    f"(pos_err={pos_err*1000:.0f} mm), holding last good q"
                )
            q_arm_cmd = self._last_good_q
        else:
            q_arm_cmd = self._slew(q_ik, q_arm)
            self._last_good_q = q_arm_cmd.copy()

        return np.concatenate([q_arm_cmd, [gripper_cmd]])
