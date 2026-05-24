"""Visual dry-run for QuestYamAgent.

Opens a MuJoCo passive viewer of the YAM arm and drives it from the Quest 3
controller via QuestYamAgent.  No real robot involved.  Use this to validate:

  * The Quest-to-YAM frame mapping (moving the controller forward should move
    the rendered EE forward in the robot base frame).
  * IK convergence over the workspace the operator actually intends to use.
  * That the clutch state machine and slew limit feel right.

Usage (right controller -> right arm of bimanual, default site = grasp_site):
    python tools/quest_mj_dryrun.py --ip 10.0.0.222 --side r

Hit Esc in the viewer or Ctrl-C in the terminal to quit.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from gello.agents.quest_yam_agent import QuestYamAgent
from i2rt.robots.utils import GripperType


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ip", type=str, default="10.0.0.222")
    p.add_argument("--side", choices=["l", "r"], default="r")
    p.add_argument("--hz", type=float, default=30.0)
    p.add_argument("--pos-scale", type=float, default=1.0)
    p.add_argument("--max-step", type=float, default=0.05, help="Per-tick joint slew limit (rad)")
    p.add_argument("--no-viewer", action="store_true",
                   help="Skip MuJoCo viewer; print EE deltas to console instead.")
    args = p.parse_args()

    xml_path = GripperType.NO_GRIPPER.get_xml_path()
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    agent = QuestYamAgent(
        which_hand=args.side,
        ip_address=args.ip,
        pos_scale=args.pos_scale,
        max_joint_step=args.max_step,
        verbose=True,
    )

    q = np.zeros(7, dtype=float)  # 6 arm + 1 gripper
    period = 1.0 / args.hz

    print(
        f"\nViewer launching.  Use the {args.side.upper()} controller; squeeze the trigger to clutch in.\n"
        f"Frame check: move controller FORWARD (away from your face) -> EE should move +X (away from robot base).\n"
        f"             move controller UP                        -> EE should move +Z.\n"
        f"             move controller RIGHT (your right)        -> EE should move -Y (robot's right).\n"
        f"If any axis is inverted, tell me which and we'll flip the mapping.\n"
    )

    ee_home = agent.kin.fk(np.zeros(6))[:3, 3].copy()
    heartbeat = {"i": 0, "last_data": False}

    def step_once() -> bool:
        nonlocal q
        # Direct probe of the reader to surface "is the Quest streaming?" without
        # having to clutch in -- otherwise an asleep headset looks identical to
        # idle and you can't tell which.
        transforms, buttons = agent.reader.get_transformations_and_buttons()
        has_data = bool(transforms) and "r" in transforms
        heartbeat["i"] += 1
        if heartbeat["i"] % 30 == 0:  # ~once a second
            if has_data:
                trig = buttons.get(f"{'left' if args.side=='l' else 'right'}Trig", (0.0,))[0]
                pos = transforms[args.side][:3, 3]
                print(
                    f"  [hb] data OK  pos=({pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f})  "
                    f"trig={trig:.2f}"
                )
            else:
                print("  [hb] NO DATA from Quest -- proximity sensor not registering?")
        heartbeat["last_data"] = has_data

        action = agent.act({"joint_positions": q})
        if args.no_viewer:
            ee = agent.kin.fk(action[:6])[:3, 3]
            d = ee - ee_home
            tag = "ACTIVE" if agent._control_active else "idle  "
            print(
                f"[{tag}]  EE-from-home (x,y,z) = ({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f})  "
                f"grip={action[6]:.2f}"
            )
        else:
            with viewer.lock():
                data.qpos[:6] = action[:6]
            mujoco.mj_forward(model, data)
            viewer.sync()
        q = action.copy()
        return True

    if args.no_viewer:
        print("Console-only mode. Squeeze the right trigger to clutch in; release to stop.")
        print(f"Reference EE-at-home = {ee_home}\n")
        try:
            last = time.time()
            while True:
                now = time.time()
                if now - last < period:
                    time.sleep(max(0.0, period - (now - last)))
                    continue
                last = now
                step_once()
        except KeyboardInterrupt:
            print("\nStopping.")
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            last = time.time()
            while viewer.is_running():
                now = time.time()
                if now - last < period:
                    time.sleep(max(0.0, period - (now - last)))
                    continue
                last = now
                step_once()
        print("Viewer closed.")


if __name__ == "__main__":
    main()
