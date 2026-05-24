import atexit
import signal
from dataclasses import dataclass
import time
from typing import Any, Optional

from PIL import Image
import torch
import tyro
from omegaconf import OmegaConf

from gello.utils.launch_utils import instantiate_from_dict, move_to_start_position
import numpy as np
# Load numpy.testing (and trimesh's scipy chain) BEFORE molmoact imports json_numpy
# and monkey-patches json.loads. numpy.testing internally does json.loads with an
# object_hook that returns types.SimpleNamespace; json_numpy's patched loads then
# blows up with "argument of type 'types.SimpleNamespace' is not iterable".
import numpy.testing  # noqa: F401
import trimesh  # noqa: F401  -- pulls in scipy.spatial which lazy-loads numpy.testing too

from gello.cameras.realsense_camera import RealSenseCamera, get_device_ids
from gello.env import RobotEnv
from gello.utils.logging_utils import log_collect_demos
from molmoact import MolmoAct
import logging
import os
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
DEVICE = os.environ.get("LEROBOT_TEST_DEVICE", "cuda") if torch.cuda.is_available() else "cpu"

# Global variables for cleanup
cleanup_in_progress = False

_env = None
_bimanual = False
_left_cfg = None
_right_cfg = None


def cleanup():
    """Clean up resources before exit."""
    global cleanup_in_progress
    if cleanup_in_progress:
        return
    cleanup_in_progress = True

    print("Cleaning up resources...")
    if _bimanual:
        move_to_start_position(_env, _bimanual, _left_cfg, _right_cfg)
    else:
        move_to_start_position(_env, _bimanual, _left_cfg)
    print("Cleanup completed.")


@dataclass
class Args:
    left_config_path: str
    """Path to the left arm configuration YAML file."""

    right_config_path: Optional[str] = None
    """Path to the right arm configuration YAML file (for bimanual operation)."""

    rerun: bool = True
    """Stream cameras, joint state/command, predicted action chunk and URDF view to the Rerun viewer."""

    urdf_path: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "i2rt", "i2rt", "robot_models", "yam", "yam.urdf",
    )
    """Path to the YAM URDF used for the 3D visualization."""

    # use_save_interface: bool = False
    # """Enable saving data with keyboard interface."""


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    cleanup()
    import os

    os._exit(0)


def main():
    # Register cleanup handlers
    # If terminated without cleanup, can leave ZMQ sockets bound causing "address in use" errors or resource leaks

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = tyro.cli(Args)

    # left, right front camera (the device id order is based on the plugged in order on the adapter)
    ids = get_device_ids()
    print(f"Found {len(ids)} camera devices")
    print(ids)

    bimanual = args.right_config_path is not None

    # Load configs
    left_cfg = OmegaConf.to_container(
        OmegaConf.load(args.left_config_path), resolve=True
    )

    camera_cfg = left_cfg["sensors"]["cameras"]

    def _make_cam(cfg: dict) -> RealSenseCamera:
        kwargs = {"device_id": cfg["device_id"]}
        for k in ("capture_width", "capture_height", "fps", "output_width", "output_height", "flip"):
            if k in cfg:
                kwargs[k] = cfg[k]
        return RealSenseCamera(**kwargs)

    cameras = {
        "left_camera":  _make_cam(camera_cfg["left_camera"]),
        "front_camera": _make_cam(camera_cfg["front_camera"]),
        "right_camera": _make_cam(camera_cfg["right_camera"]),
    }

    if bimanual:
        right_cfg = OmegaConf.to_container(
            OmegaConf.load(args.right_config_path), resolve=True
        )

    # Create robot(s)
    left_robot_cfg = left_cfg["robot"]
    if isinstance(left_robot_cfg.get("config"), str):
        left_robot_cfg["config"] = OmegaConf.to_container(
            OmegaConf.load(left_robot_cfg["config"]), resolve=True
        )

    left_robot = instantiate_from_dict(left_robot_cfg)

    if bimanual:
        from gello.robots.robot import BimanualRobot

        right_robot_cfg = right_cfg["robot"]
        if isinstance(right_robot_cfg.get("config"), str):
            right_robot_cfg["config"] = OmegaConf.to_container(
                OmegaConf.load(right_robot_cfg["config"]), resolve=True
            )

        right_robot = instantiate_from_dict(right_robot_cfg)
        robot = BimanualRobot(left_robot, right_robot)

        # For bimanual, use the left config for general settings (hz, etc.)
        cfg = left_cfg
    else:
        robot = left_robot
        cfg = left_cfg

    from gello.env import RobotEnv
    env = RobotEnv(robot, control_rate_hz=cfg.get("hz", 30), camera_dict=cameras)

    # Store global variables for cleanup
    global _env, _bimanual, _left_cfg, _right_cfg
    _env = env
    _bimanual = bimanual
    _left_cfg = left_cfg
    _right_cfg = right_cfg if bimanual else None

    # Move robot to start_joints position if specified in config
    from gello.utils.launch_utils import move_to_start_position

    if bimanual:
        move_to_start_position(env, bimanual, left_cfg, right_cfg)
    else:
        move_to_start_position(env, bimanual, left_cfg)

    print(
        f"Launching robot: {robot.__class__.__name__}"
    )
    print(f"Control loop: {cfg.get('hz', 30)} Hz")

    molmoact = MolmoAct()

    viz = None
    if args.rerun:
        from rerun_yam_viz import YamRerunVisualizer
        viz = YamRerunVisualizer(
            urdf_path=args.urdf_path,
            bimanual=bimanual,
            spawn=True,
        )

    run_control_loop_eval(
        env,
        policy=molmoact,
        instruction=left_cfg["storage"]["language_instruction"],
        viz=viz,
    )


def run_control_loop_eval(
    env: RobotEnv,
    policy: MolmoAct = None,
    instruction: str = None,
    viz=None,
) -> None:
    """Run the main control loop.

    Args:
        env: Robot environment
        agent: Agent for control
        save_interface: Optional save interface for data collection
        print_timing: Whether to print timing information
        use_colors: Whether to use colored terminal output
    """
    start_time = time.time()
    obs = env.get_obs()
    logger.info("Starting policy inference...")

    t_step = 0
    t_inf = 0
    while True:
        log_collect_demos("Running policy inference...", "info")
        input_dict = policy.prepare_input(obs, instruction)
        start_time = time.time()
        actions = policy.inference(input_dict)["actions"]
        inference_time = time.time() - start_time
        log_collect_demos(f"Policy inference completed in {inference_time:.3f}s", "success")
        log_collect_demos(f"Generated {len(actions)} action(s)", "data_info")
        if viz is not None:
            viz.log_predicted_chunk(np.asarray(actions), t_inf)
        t_inf += 1
        for i in range(len(actions)):
            obs, t_step = dynamic_smoothing(env, np.array(actions[i]), viz=viz, t_step=t_step)

def dynamic_smoothing(
                env,
                target_joints: np.ndarray,
                viz=None,
                t_step: int = 0,
            ):
    curr_joints = env.get_obs()["joint_positions"]

    max_delta = (np.abs(curr_joints - target_joints)).max()
    steps = min(int(max_delta / 0.01), 100)
    if steps <= 1:
        obs = env.step(target_joints)
        if viz is not None:
            viz.log_command(target_joints, t_step)
            viz.log_obs(obs, t_step)
        return obs, t_step + 1
    print(f"Moving to start position with {steps} steps")

    # print(f"Moving robot to target joints position: {target_joints}")
    obs = None
    for jnt in np.linspace(curr_joints, target_joints, steps):
        obs = env.step(jnt)
        if viz is not None:
            viz.log_command(jnt, t_step)
            viz.log_obs(obs, t_step)
        t_step += 1
        time.sleep(0.001)
    return obs, t_step

if __name__ == "__main__":
    main()