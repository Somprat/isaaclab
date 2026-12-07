# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MPC-clip reference clock aligned to the :class:`reset_to_mpc_clip_start` placement."""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .hand_commands import HandPositionCommandCfg
from .lipm_commands import robot_com
from .mpc_lip_motion import FOOT_CONTACT_OFFSET, FOOT_LINKS, MpcLipMotionLibrary


class MpcMotionCommand(CommandTerm):
    """Expose MPC clip targets one control step ahead, without setting robot state.

    Uses the first clip of the library only, matching the reset event. Targets are
    shifted by the same fixed translation as the reset (clip row-0 pelvis xy to the
    env origin, env-origin z added), so they do not depend on the robot's state.

    ``reference`` holds ``joint_pos``/``joint_vel`` (robot joint order),
    ``pelvis_pos``/``torso_pos`` (body frame origins), ``com_pos``/``com_vel`` (MPC whole-body CoM),
    ``foot_pos``/``foot_vel`` (MPC foot contact points) and ``support_mask``
    (MPC contact schedule). The CoM, foot and support keys reuse the LIPM
    command's names, so the existing ``lipm_mdp`` CoM, foot, support, swing and
    slip terms read MPC targets unchanged. ``command`` is the reference pelvis
    velocity (x, y in the robot heading frame, world yaw rate).
    """

    def __init__(self, cfg: MpcMotionCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.library = MpcLipMotionLibrary(cfg.motion_file, self.robot.joint_names, ["pelvis", "torso_link"], self.device)
        if list(cfg.foot_body_names) != list(FOOT_LINKS):
            raise ValueError(f"MPC foot targets are defined on {FOOT_LINKS}")
        self.foot_ids = [self.robot.body_names.index(name) for name in cfg.foot_body_names]
        self.foot_offsets = torch.tensor(FOOT_CONTACT_OFFSET, device=self.device).expand(self.num_envs, 2, 3)
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_times = torch.zeros(self.num_envs, device=self.device)
        start = self.library.sample(self.clip_ids[:1], self.start_times[:1])["body_pos_w"][0, 0].clone()
        start[2] = 0
        self.shift = env.scene.env_origins - start
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        # MPC reset aligns only translation, so clip headings need no rotation.
        self.rotation = torch.zeros(self.num_envs, 4, device=self.device)
        self.rotation[:, 3] = 1.0
        ids = torch.arange(self.num_envs, device=self.device)
        self.reference = self._targets(ids, self.start_times + env.step_dt)
        for name in ("com_position_error", "pelvis_height_error", "torso_origin_height_m", "contact_agreement"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self._command

    def foot_positions(self):
        """MPC contact points from Isaac ankle-roll link poses, ordered left, right."""
        q = self.robot.data.body_quat_w.torch[:, self.foot_ids]
        return self.robot.data.body_pos_w.torch[:, self.foot_ids] + quat_apply(q, self.foot_offsets)

    def foot_velocities(self):
        """World velocity at the contact points: link-origin velocity plus omega cross offset."""
        data = self.robot.data
        offset = quat_apply(data.body_link_quat_w.torch[:, self.foot_ids], self.foot_offsets)
        return data.body_link_lin_vel_w.torch[:, self.foot_ids] + torch.cross(
            data.body_link_ang_vel_w.torch[:, self.foot_ids], offset, dim=-1
        )

    def foot_contacts(self, force_threshold=10.0, sensor_name="contact_forces"):
        """Current net-force contact flags, ordered left, right."""
        sensor = self._env.scene[sensor_name]
        ids = [sensor.body_names.index(name) for name in self.cfg.foot_body_names]
        forces = sensor.data.net_forces_w
        forces = forces.torch if hasattr(forces, "torch") else forces
        return forces[:, ids].norm(dim=-1) > force_threshold

    def _targets(self, ids, times):
        data = self.library.sample(self.clip_ids[ids], times)
        shift = self.shift[ids]
        self.phase[ids] = data["phase"]
        forward = torch.zeros_like(data["body_pos_w"][:, 0])
        forward[:, 0] = 1.0
        pelvis_forward = quat_apply(data["body_quat_w"][:, 0], forward)
        heading = torch.atan2(pelvis_forward[:, 1], pelvis_forward[:, 0])
        velocity = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w.torch[ids]), data["body_lin_vel_w"][:, 0])
        self._command[ids, :2] = velocity[:, :2]
        self._command[ids, 2] = data["body_ang_vel_w"][:, 0, 2]
        return {
            "joint_pos": data["joint_pos"],
            "joint_vel": data["joint_vel"],
            "heading": heading,
            "pelvis_pos": data["body_pos_w"][:, 0] + shift,
            "torso_pos": data["body_pos_w"][:, 1] + shift,
            "com_pos": data["mpc_com_pos_w"] + shift,
            "com_vel": data["mpc_com_vel_w"],
            "foot_pos": data["mpc_foot_pos_w"] + shift[:, None],
            "foot_vel": data["mpc_foot_vel_w"],
            "support_mask": data["mpc_contact"],
        }

    def _set_targets(self, ids, times):
        for key, value in self._targets(ids, times).items():
            self.reference[key][ids] = value

    def _resample_command(self, env_ids):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self.start_times[ids] = 0
        self._set_targets(ids, self.start_times[ids] + self._env.step_dt)

    def _update_command(self):
        ids = torch.arange(self.num_envs, device=self.device)
        self._set_targets(ids, self.start_times + (self._env.episode_length_buf + 1) * self._env.step_dt)

    def _update_metrics(self):
        data = self.robot.data
        com, _ = robot_com(self.robot)
        ground = self._env.scene.env_origins[:, 2]
        pelvis = data.body_pos_w.torch[:, self.robot.body_names.index("pelvis"), 2]
        torso = data.body_pos_w.torch[:, self.robot.body_names.index("torso_link"), 2]
        self.metrics["com_position_error"][:] = (com - self.reference["com_pos"]).norm(dim=-1)
        self.metrics["pelvis_height_error"][:] = (pelvis - self.reference["pelvis_pos"][:, 2]).abs()
        self.metrics["torso_origin_height_m"][:] = torso - ground
        agreement = self.foot_contacts() == self.reference["support_mask"]
        self.metrics["contact_agreement"][:] = agreement.float().mean(-1)


@configclass
class MpcMotionCommandCfg(CommandTermCfg):
    class_type: type = MpcMotionCommand
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    asset_name: str = "robot"
    motion_file: str = MISSING
    """MPC clip NPZ; use the same file as the ``reset_to_mpc_clip_start`` event."""
    foot_body_names: tuple[str, str] = FOOT_LINKS


@configclass
class MpcGradualHandPositionCommandCfg(HandPositionCommandCfg):
    """Reach the earlier final hand goals without a separate 5 cm X ramp."""

    target_frame: str = "world"
    orientation_frame: str = "world"
    horizontal_hold: bool = False
    left_position: tuple[float, float, float] = (0.245238359, 0.151653753, 0.041230731)
    right_position: tuple[float, float, float] = (0.245238359, -0.151643753, 0.041230731)
    left_orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    right_orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    # Include the earlier 5 cm reduction in the reach endpoint, not as a second timed shift.
    left_reach_offset: tuple[float, float, float] = (0.10739560465512467, 0.026332706505700465, 0.158769269)
    right_reach_offset: tuple[float, float, float] = (0.10935026853875714, -0.014757519561061638, 0.158769269)
    initial_hold_s: float = 1.0
    reach_duration_s: float = 6.0
    initial_reach_fraction: float = 0.1
    reach_fraction: float = 1.0
    curriculum_steps: int = 10000
    world_x_reach_reduction_m: float = 0.0
