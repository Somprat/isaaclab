"""Capture one MPC policy episode, then render its joint targets without physics.

Policy actions are generated during an Isaac physics rollout. The output video
places the resulting 29 joint-position targets exactly in MuJoCo, using the
measured pelvis pose from the same step. It has no PD or physics stepping.
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

import isaaclab_tasks  # noqa: F401  Register task configs.
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import to_dict
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=18.8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    if not args.checkpoint.is_file() or not args.motion.is_file():
        parser.error("Checkpoint and motion must exist")

    motion = str(args.motion.resolve())
    cfg, agent = resolve_task_config(
        "Isaac-Velocity-Flat-G1",
        "rsl_rl_cfg_entry_point",
        overrides=[
            "presets=mpc_height",
            f"env.commands.base_velocity.motion_file={motion}",
            f"env.events.reset_mpc_clip_start.params.motion_file={motion}",
        ],
    )
    cfg.scene.num_envs = 1
    torch.manual_seed(agent.seed)
    records = []
    joint_names = None
    dt = cfg.sim.dt * cfg.decimation
    steps = round(args.duration / dt)

    with launch_simulation(cfg, {"headless": True}):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            runner = OnPolicyRunner(wrapped, to_dict(agent), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint.resolve()), map_location=agent.device)
            policy = runner.get_inference_policy(device=env.device)
            observations = wrapped.get_observations()
            robot = env.scene["robot"]
            joint_names = list(robot.joint_names)
            with torch.inference_mode():
                for step in range(steps):
                    root = torch.cat((robot.data.root_link_pos_w.torch[0], robot.data.root_link_quat_w.torch[0]))
                    actions = policy(observations)
                    observations, _, done, _ = wrapped.step(actions)
                    if bool(done.any()):
                        print(f"Episode ended at {step * dt:.2f} s; stopping before auto-reset frame", flush=True)
                        break
                    targets = robot.data.joint_pos_target.torch[0]
                    records.append(torch.cat((root, targets)).cpu().numpy().copy())
                    if step % 100 == 0:
                        print(f"Captured step {step}/{steps}", flush=True)
        finally:
            env.close()

    if not records:
        raise RuntimeError("No policy target frames captured")
    args.output.mkdir(parents=True)
    frames = np.asarray(records)
    np.savez_compressed(args.output / "joint_targets.npz", frames=frames, joint_names=joint_names, dt=dt)

    root = Path(__file__).resolve().parents[2]
    xml = root / "wb_humanoid_mpc/robot_models/unitree_g1/g1_description/urdf/g1_29dof.xml"
    tree = ET.parse(xml)
    tree.getroot().find("compiler").set("meshdir", str(xml.parent.parent / "meshes"))
    visual = tree.getroot().find("visual")
    if visual is None:
        visual = ET.SubElement(tree.getroot(), "visual")
    settings = visual.find("global")
    if settings is None:
        settings = ET.SubElement(visual, "global")
    settings.set("offwidth", "960")
    settings.set("offheight", "720")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    data = mujoco.MjData(model)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    if min(joint_ids) < 0:
        raise RuntimeError("MuJoCo model is missing a recorded joint")
    addresses = model.jnt_qposadr[joint_ids]
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = -55, -15, 2.5
    with mujoco.Renderer(model, height=720, width=960) as renderer, imageio.get_writer(
        args.output / "ppo_joint_targets_no_pd.mp4", fps=round(1 / dt), codec="libx264", quality=8, macro_block_size=1
    ) as writer:
        for step, frame in enumerate(frames):
            data.qpos[:3] = frame[:3]
            data.qpos[3:7] = frame[[6, 3, 4, 5]]  # Isaac xyzw -> MuJoCo wxyz.
            data.qpos[addresses] = frame[7:]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = [frame[0], frame[1], 0.75]
            renderer.update_scene(data, camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 960, 48), fill=(15, 20, 25))
            draw.text((12, 9), f"PPO joint targets; measured pelvis | {step * dt:.2f} s", fill="white")
            draw.text((12, 27), "Exact joint placement; no PD or physics in this render", fill="white")
            writer.append_data(np.asarray(image))

    (args.output / "metadata.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "motion": motion,
        "frames": len(frames),
        "fps": round(1 / dt),
        "capture": "policy inference with Isaac physics; joint targets sampled after each action",
        "render": "MuJoCo exact joint placement with measured pre-action pelvis pose; no PD or physics stepping",
        "episode_stopped_before_reset": len(frames) < steps,
    }, indent=2) + "\n")
    print(f"Saved {args.output / 'ppo_joint_targets_no_pd.mp4'}", flush=True)


if __name__ == "__main__":
    main()
