"""Offline smoke test for QuestYamAgent.

No robot involved.  Reads from the Quest, feeds the agent a fake robot
observation (q_arm = zeros, gripper = 0), and prints what action the agent
would issue.  Use to verify the clutch state machine, IK convergence, and the
workspace clamp before hooking the agent up to a real arm.

Usage:
    python tools/quest_agent_smoketest.py --ip 10.0.0.222 --side r
"""

import argparse
import time

import numpy as np

from gello.agents.quest_yam_agent import QuestYamAgent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ip", type=str, default="10.0.0.222")
    p.add_argument("--side", choices=["l", "r"], default="r")
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--pos-scale", type=float, default=1.0)
    args = p.parse_args()

    agent = QuestYamAgent(
        which_hand=args.side,
        ip_address=args.ip,
        pos_scale=args.pos_scale,
        verbose=True,
    )

    # Fake robot: 6 arm joints + 1 gripper, all at zero.
    q = np.zeros(7, dtype=float)
    print(f"Smoketest started ({args.side}-controller). Squeeze trigger to clutch in.\n")

    period = 1.0 / args.hz
    last = time.time()
    try:
        while True:
            now = time.time()
            if now - last < period:
                time.sleep(max(0.0, period - (now - last)))
                continue
            last = now

            action = agent.act({"joint_positions": q})
            dq = action[:6] - q[:6]
            grip = action[6]
            tag = "ACTIVE" if agent._control_active else "idle  "
            print(
                f"[{tag}]  dq={np.array2string(dq, precision=3, suppress_small=True)}  "
                f"grip={grip:.2f}"
            )
            # Pretend the robot perfectly tracks; feed back the commanded q.
            q = action.copy()
    except KeyboardInterrupt:
        print("\nStopping.")


if __name__ == "__main__":
    main()
