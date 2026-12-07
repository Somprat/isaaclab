# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Device-resident sampling of unconditioned MPC clips that track a LIP reference."""

from pathlib import Path

import numpy as np
import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .reference_motion import ReferenceMotionLibrary, contact_phase

# MPC foot contact point (foot_l/r_contact) in the ankle-roll link frame, from the MPC task's
# contact_frame_translation. mpc_foot_pos_w is this point, not the Isaac sole point.
FOOT_CONTACT_OFFSET = (0.035, 0.0, -0.035)
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


def foot_contact_pos_w(ankle_pos_w: torch.Tensor, ankle_quat_w: torch.Tensor) -> torch.Tensor:
    """World position of the MPC contact point from ankle-roll link poses (xyzw), shape (..., 3)."""
    offset = torch.tensor(FOOT_CONTACT_OFFSET, dtype=ankle_pos_w.dtype, device=ankle_pos_w.device)
    return ankle_pos_w + quat_apply(ankle_quat_w, offset.expand_as(ankle_pos_w))


def forward_difference(values: np.ndarray, fps: float) -> np.ndarray:
    """Row ``t`` holds ``(values[t + 1] - values[t]) * fps``; the last row repeats the previous one."""
    rate = np.diff(values, axis=0) * fps
    return np.concatenate((rate, rate[-1:]))


class MpcLipMotionLibrary(ReferenceMotionLibrary):
    """MPC joint, body, CoM, foot and contact targets on one clock; no LIP fields are used.

    Every row is the post-step MPC state at time ``(row + 1) / fps``. Sample times
    are seconds relative to the first stored row, as in :class:`ReferenceMotionLibrary`.
    Continuous fields interpolate linearly (body quaternions use slerp and are
    converted wxyz -> xyzw).

    ``mpc_foot_pos_w`` is the MPC foot contact point from the clip's MPC
    forward-kinematics ankle-roll poses plus :data:`FOOT_CONTACT_OFFSET`;
    ``mpc_foot_vel_w`` is its forward difference, matching the clip's body
    velocities (the last row repeats the previous one). Measure Isaac feet with
    :func:`foot_contact_pos_w`. ``mpc_contact`` is the mode-schedule contact flags
    MPC used at each row, sample-and-hold, ordered left, right. ``phase`` is
    unwrapped radians anchored at left-only onsets of ``mpc_contact``. The CoM
    target is ``mpc_com_pos_w``, the MPC model's whole-body CoM, and
    ``mpc_com_vel_w`` is its forward difference. All world
    positions are in the clip's world frame; callers apply any reset alignment.
    """

    CONTINUOUS = (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "mpc_com_pos_w",
        "mpc_com_vel_w",
        "mpc_foot_pos_w",
        "mpc_foot_vel_w",
        "phase",
    )
    CONTACTS = ("mpc_contact",)

    def __init__(self, path: str, joint_names: list[str], body_names: list[str], device: str):
        source = Path(path).expanduser()
        files = [source] if source.is_file() and source.suffix == ".npz" else sorted(source.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No NPZ reference motions in {path}")
        fields = {name: [] for name in self.CONTINUOUS + self.CONTACTS}
        offsets, lengths, fps_values = [], [], []
        offset = 0
        for file in files:
            with np.load(file, allow_pickle=False) as data:
                joints = data["joint_names"].astype(str).tolist()
                bodies = data["body_names"].astype(str).tolist()
                if len(joints) != len(joint_names) or set(joints) != set(joint_names):
                    raise ValueError(f"Reference/robot joint names differ: {file}")
                if not set(body_names).issubset(bodies):
                    raise ValueError(f"Missing reference bodies in {file}: {set(body_names) - set(bodies)}")
                if not set(FOOT_LINKS).issubset(bodies):
                    raise ValueError(f"Missing MPC foot links in {file}: {set(FOOT_LINKS) - set(bodies)}")
                ji = [joints.index(name) for name in joint_names]
                bi = [bodies.index(name) for name in body_names]
                n = len(data["joint_pos"])
                fps = float(data["fps"].item())
                if n < 2 or not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f"Invalid reference frame count/fps: {file}")
                contacts = data["contact_names"].astype(str).tolist()
                feet = [contacts.index("foot_l_contact"), contacts.index("foot_r_contact")]
                mpc_contact = data["contact_flags"][:, feet]
                fi = [bodies.index(name) for name in FOOT_LINKS]
                ankle_quat = torch.from_numpy(data["body_quat_w"][:, fi][..., [1, 2, 3, 0]].astype(np.float64))
                ankle_pos = torch.from_numpy(data["body_pos_w"][:, fi].astype(np.float64))
                foot_pos = foot_contact_pos_w(ankle_pos, ankle_quat).numpy()
                foot_vel = forward_difference(foot_pos, fps)
                values = {
                    "joint_pos": data["joint_pos"][:, ji],
                    "joint_vel": data["joint_vel"][:, ji],
                    "mpc_contact": mpc_contact,
                    "phase": contact_phase(mpc_contact),
                    "mpc_foot_pos_w": foot_pos,
                    "mpc_foot_vel_w": foot_vel,
                }
                for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
                    values[name] = data[name][:, bi]
                expected = {"com_pos_w": (n, 3), "contact_flags": (n, len(contacts))}
                if any(data[name].shape != shape for name, shape in expected.items()):
                    raise ValueError(f"Invalid CoM/contact array shapes: {file}")
                values["mpc_com_pos_w"] = data["com_pos_w"]
                values["mpc_com_vel_w"] = forward_difference(data["com_pos_w"].astype(np.float64), fps)
                values["body_quat_w"] = values["body_quat_w"][..., [1, 2, 3, 0]]
                if any(len(value) != n or not np.isfinite(value).all() for value in values.values()):
                    raise ValueError(f"Invalid/nonfinite reference arrays: {file}")
                if not all(np.isin(values[name], [0, 1]).all() for name in self.CONTACTS):
                    raise ValueError(f"Contact flags must be 0/1: {file}")
                for name, value in values.items():
                    fields[name].append(value)
                offsets.append(offset)
                lengths.append(n)
                fps_values.append(fps)
                offset += n
        self.files = files
        self.data = {
            name: torch.tensor(np.concatenate(fields[name]), dtype=torch.float32, device=device)
            for name in self.CONTINUOUS
        }
        self.contacts = {
            name: torch.tensor(np.concatenate(fields[name]), dtype=torch.bool, device=device) for name in self.CONTACTS
        }
        self.offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        self.fps = torch.tensor(fps_values, dtype=torch.float32, device=device)
        self.durations = (self.lengths - 1) / self.fps

    def sample(self, clip_ids: torch.Tensor, times: torch.Tensor) -> dict[str, torch.Tensor]:
        """Sample all fields at the same clip time; contacts hold the latest row at or before it."""
        result = super().sample(clip_ids, times)
        frame = torch.minimum(times.clamp_min(0) * self.fps[clip_ids], (self.lengths[clip_ids] - 1).float())
        row = self.offsets[clip_ids] + frame.floor().long()
        for name, values in self.contacts.items():
            result[name] = values[row]
        return result


class reset_to_mpc_clip_start(ManagerTermBase):
    """Reset event: place the robot once in the first row of an MPC clip.

    Writes the pelvis (root link) pose and velocity and every joint position and
    velocity from row 0. The clip is shifted so its pelvis xy lands on the env
    origin; height, orientation and velocities are used exactly as stored, with no
    lift. Nothing is written after reset: actions and physics move the robot.
    """

    def __init__(self, cfg: EventTermCfg, env):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        robot = env.scene[asset_cfg.name]
        root = robot.body_names[0]
        library = MpcLipMotionLibrary(cfg.params["motion_file"], robot.joint_names, [root], env.device)
        start = library.sample(torch.zeros(1, dtype=torch.long, device=env.device), torch.zeros(1, device=env.device))
        self.root_pose = torch.cat((start["body_pos_w"][0, 0], start["body_quat_w"][0, 0]))
        self.root_pose[:2] = 0
        self.root_velocity = torch.cat((start["body_lin_vel_w"][0, 0], start["body_ang_vel_w"][0, 0]))
        self.joint_pos = start["joint_pos"][0]
        self.joint_vel = start["joint_vel"][0]

    def __call__(
        self, env, env_ids: torch.Tensor, motion_file: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
    ):
        robot = env.scene[asset_cfg.name]
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]  # also accepts slice(None)
        n = len(env_ids)
        pose = self.root_pose.repeat(n, 1)
        pose[:, :3] += env.scene.env_origins[env_ids]
        # Clip body velocities are link-origin velocities.
        robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        robot.write_root_link_velocity_to_sim_index(root_velocity=self.root_velocity.repeat(n, 1), env_ids=env_ids)
        robot.write_joint_position_to_sim_index(position=self.joint_pos.repeat(n, 1), env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=self.joint_vel.repeat(n, 1), env_ids=env_ids)
