"""Hold a height-calibration posture in IsaacLab with physics (no policy, no walking).

The G1 starts at the calibrated pelvis pose and 29 joint positions, which are also its PD targets.
The base is floating, gravity and contacts are on, and no state is written after the initial reset.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import warp as wp
from scipy.spatial.transform import Rotation

wp.config.enable_backward = False

from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from isaaclab.app import launch_simulation
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
from isaaclab_tasks.core.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg
from isaaclab_tasks.core.velocity.mdp.lipm_commands import robot_com
from isaaclab_tasks.utils import resolve_task_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LIPM"))
from capture_g1_initial_state import load_calibration, quat_xyzw_from_zyx

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ANKLES = tuple(f"{side}_ankle_{axis}_joint" for side in ("left", "right") for axis in ("pitch", "roll"))
CONTACT_THRESHOLD_N = 10.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()
    calibration = load_calibration(args.calibration)
    x, y, z, yaw, pitch, roll = calibration["base_pose_xyz_yaw_pitch_roll"]
    target_joints = dict(zip(calibration["joint_names"], calibration["joint_pos"], strict=True))

    cfg, _ = resolve_task_config("Isaac-Velocity-Flat-G1", "rsl_rl_cfg_entry_point", overrides=["presets=lipm"])
    # Keep the lipm robot, actuators, and physics; drop the reference command and everything that can reset.
    nominal = G1FlatEnvCfg()
    cfg.commands = nominal.commands
    cfg.commands.base_velocity.debug_vis = False
    cfg.observations = nominal.observations
    cfg.rewards = {}
    cfg.terminations = {}
    cfg.scene.num_envs = 1
    cfg.seed = 42
    # Zero actions command the default joint positions, so these are also the PD targets.
    init = cfg.scene.robot.init_state
    init.pos = (x, y, z)
    init.rot = quat_xyzw_from_zyx(yaw, pitch, roll)
    init.joint_pos = target_joints
    init.joint_vel = {".*": 0.0}

    step_dt = cfg.sim.dt * cfg.decimation
    steps = round(args.duration / step_dt)
    args.output.mkdir(parents=True)
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.default_visualizer_cfg = NewtonGLVisualizerCfg(
        headless=True,
        eye=(2.0, -2.4, 1.2),
        lookat=(0.0, 0.0, 0.5),
        window_width=960,
        window_height=720,
        streaming_view=False,
    )
    cfg.video_recorders = [
        VideoRecorderCfg(
            source="viz:newton_gl",
            output_dir=str(args.output.resolve()),
            output_filename_prefix="posture_physics",
            video_length=steps,
            video_interval=0,
            step_offset=0,
            fps=round(1 / step_dt),
        )
    ]

    with launch_simulation(cfg, {"headless": True}):
        from isaaclab.envs import ManagerBasedRLEnv

        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            env.reset()
            robot = env.scene["robot"]
            sensor = env.scene["contact_forces"]
            origin = env.scene.env_origins[0]
            torso_id = robot.body_names.index("torso_link")
            sensor_ids = [sensor.body_names.index(name) for name in FEET]
            q_target = torch.tensor([target_joints[name] for name in robot.joint_names], device=env.device)
            placement_error = (robot.data.joint_pos.torch[0] - q_target).abs().max().item()
            root_error = (
                (robot.data.root_pos_w.torch[0] - origin - torch.tensor((x, y, z), device=env.device)).abs().max().item()
            )
            if placement_error > 1e-5 or root_error > 1e-6:
                raise RuntimeError(f"Placement mismatch: joint {placement_error:.3e} rad, root {root_error:.3e} m")

            def sample(time):
                com = (robot_com(robot)[0][0] - origin).tolist()
                quat = robot.data.body_quat_w.torch[0, torso_id].tolist()  # xyzw
                forces = sensor.data.net_forces_w.torch[0, sensor_ids].tolist()
                torso_yaw, torso_pitch, torso_roll = Rotation.from_quat(quat).as_euler("ZYX")
                row = {"time_s": time}
                row.update({f"com_{axis}_m": value for axis, value in zip("xyz", com)})
                row.update({f"torso_quat_{axis}": value for axis, value in zip("xyzw", quat)})
                row.update(torso_roll_rad=torso_roll, torso_pitch_rad=torso_pitch, torso_yaw_rad=torso_yaw)
                for side, force in zip(("left", "right"), forces):
                    row.update({f"{side}_foot_force_{axis}_n": value for axis, value in zip("xyz", force)})
                    row[f"{side}_foot_contact"] = int(sum(f * f for f in force) ** 0.5 > CONTACT_THRESHOLD_N)
                joint_pos = dict(zip(robot.joint_names, robot.data.joint_pos.torch[0].tolist()))
                row.update({f"{name}_rad": joint_pos[name] for name in ANKLES})
                torques = robot.actuators.applied_effort.torch[0].tolist()
                row.update({f"{name}_torque_nm": value for name, value in zip(robot.joint_names, torques)})
                return row

            initial_com = (robot_com(robot)[0][0] - origin).tolist()
            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            rows = []
            with torch.inference_mode():
                for step in range(steps):
                    env.step(action)
                    target_error = (robot.data.joint_pos_target.torch[0] - q_target).abs().max().item()
                    if target_error > 1e-5:
                        raise RuntimeError(f"PD targets differ from the calibration by {target_error:.3e} rad")
                    rows.append(sample((step + 1) * step_dt))
            limits = dict(zip(robot.joint_names, robot.data.joint_effort_limits.torch[0].tolist()))
        finally:
            env.close()

    with (args.output / "posture_physics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "mode": "IsaacLab physics; floating base; PD targets fixed at the calibrated joints; no policy inference",
        "calibration": str(args.calibration.resolve()),
        "duration_s": steps * step_dt,
        "sample_dt_s": step_dt,
        "initial_com_m": initial_com,
        "max_initial_joint_error_rad": placement_error,
        "max_initial_root_error_m": root_error,
        "foot_contact_threshold_n": CONTACT_THRESHOLD_N,
        "joint_effort_limits_nm": limits,
        "torque_note": "Implicit-actuator PD estimate clipped to the effort limit, sampled once per control step.",
    }
    (args.output / "posture_physics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
