"""Quest 3 connection sanity check.

Streams controller poses + buttons from the headset to stdout. No robot involved.

Usage (wifi adb, default):
    python tools/quest_print.py --ip 10.0.0.222

Usage (USB):
    python tools/quest_print.py --usb

Put the headset on so the OS knows the controllers are active; otherwise the
teleop app publishes nothing.

Trigger button on the controller shows up as ``leftTrig`` / ``rightTrig`` floats.
Side grip is ``leftGrip`` / ``rightGrip``. The 4x4 matrices are the controller
poses in the Quest's room-scale frame.
"""

import argparse
import time

import numpy as np
from oculus_reader import OculusReader


def fmt_xyz(T: np.ndarray) -> str:
    x, y, z = T[0, 3], T[1, 3], T[2, 3]
    return f"({x:+.3f}, {y:+.3f}, {z:+.3f})"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ip", type=str, default=None, help="Quest IP for wifi adb")
    p.add_argument("--usb", action="store_true", help="Force USB adb")
    p.add_argument("--hz", type=float, default=10.0, help="Print rate")
    args = p.parse_args()

    if args.ip and args.usb:
        raise SystemExit("--ip and --usb are mutually exclusive")
    if not args.ip and not args.usb:
        raise SystemExit("Pass --ip <quest-ip> or --usb")

    reader = OculusReader(ip_address=args.ip if args.ip else None)
    print(f"OculusReader started ({'wifi ' + args.ip if args.ip else 'USB'}). Put on the headset. Ctrl-C to exit.\n")

    period = 1.0 / args.hz
    last = time.time()
    blank_streak = 0
    try:
        while True:
            now = time.time()
            if now - last < period:
                time.sleep(max(0, period - (now - last)))
                continue
            last = now

            transforms, buttons = reader.get_transformations_and_buttons()
            if not transforms:
                blank_streak += 1
                if blank_streak % 10 == 1:
                    print("  (no data yet — wear the headset and wake controllers)")
                continue
            blank_streak = 0

            l_str = fmt_xyz(transforms["l"]) if "l" in transforms else "n/a"
            r_str = fmt_xyz(transforms["r"]) if "r" in transforms else "n/a"
            l_trig = buttons.get("leftTrig", (0,))[0]
            r_trig = buttons.get("rightTrig", (0,))[0]
            l_grip = buttons.get("leftGrip", (0,))[0]
            r_grip = buttons.get("rightGrip", (0,))[0]
            face_keys = " ".join(k for k in ("A", "B", "X", "Y") if buttons.get(k))
            print(
                f"L pos={l_str}  trig={l_trig:.2f}  grip={l_grip:.2f}  |  "
                f"R pos={r_str}  trig={r_trig:.2f}  grip={r_grip:.2f}  |  {face_keys}"
            )
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        reader.stop()


if __name__ == "__main__":
    main()
