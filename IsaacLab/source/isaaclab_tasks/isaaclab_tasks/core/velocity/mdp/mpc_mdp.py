# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observations and soft tracking rewards for MPC lower-body, pelvis and torso-height references.

Joint terms take ``asset_cfg`` joints explicitly; select legs and waist only so
online-IK-owned arms are never tracked. CoM, foot, support, swing and slip
terms are the ``lipm_mdp`` functions, which read the :class:`MpcMotionCommand`.
"""

import math

import torch

from isaaclab.managers import SceneEntityCfg

from .lipm_mdp import tracking_errors

LOWER_BODY_JOINTS = [".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*"]


def _check_std(std: float):
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Tracking std must be finite and positive")


def joint_errors(env, asset_cfg: SceneEntityCfg, command_name: str = "base_velocity"):
    """Reference-minus-actual position (rad) and velocity (rad/s) errors of the selected joints."""
    command = env.command_manager.get_term(command_name)
    data = command.robot.data
    ids = asset_cfg.joint_ids
    return (
        command.reference["joint_pos"][:, ids] - data.joint_pos.torch[:, ids],
        command.reference["joint_vel"][:, ids] - data.joint_vel.torch[:, ids],
    )


def pelvis_height_error(env, command_name: str = "base_velocity"):
    """Reference-minus-actual pelvis link-origin height (m)."""
    command = env.command_manager.get_term(command_name)
    robot = command.robot
    actual = robot.data.body_pos_w.torch[:, robot.body_names.index("pelvis"), 2]
    return command.reference["pelvis_pos"][:, 2] - actual


def torso_origin_height(env, command_name: str = "base_velocity"):
    """``torso_link`` frame-origin height above the env origin (m); not the torso CoM."""
    robot = env.command_manager.get_term(command_name).robot
    return robot.data.body_pos_w.torch[:, robot.body_names.index("torso_link"), 2] - env.scene.env_origins[:, 2]


def torso_origin_height_error(env, target: float | None = 0.65, command_name: str = "base_velocity"):
    """Desired minus measured torso-origin height; ``None`` follows the current MPC clip frame."""
    actual = torso_origin_height(env, command_name)
    if target is None:
        command = env.command_manager.get_term(command_name)
        return command.reference["torso_pos"][:, 2] - env.scene.env_origins[:, 2] - actual
    return target - actual


def mpc_targets(env, asset_cfg: SceneEntityCfg, torso_target: float | None = 0.65, command_name: str = "base_velocity"):
    """2J + 18 values: joint position/velocity errors (J each), pelvis-height error (1),
    torso-origin height error to ``torso_target`` or the clip frame (1), foot errors (6), CoM
    position/velocity errors (6), planned support (2) and phase sin/cos (2).

    Height errors are target minus actual, in meters.

    Foot and CoM errors are in the robot heading frame, as in ``lipm_targets``.
    """
    command = env.command_manager.get_term(command_name)
    position, velocity = joint_errors(env, asset_cfg, command_name)
    feet, com, com_vel = tracking_errors(env, command_name)
    return torch.cat(
        (
            position,
            velocity,
            pelvis_height_error(env, command_name)[:, None],
            torso_origin_height_error(env, torso_target, command_name)[:, None],
            feet.flatten(1),
            com,
            com_vel,
            command.reference["support_mask"].float(),
            command.phase.sin()[:, None],
            command.phase.cos()[:, None],
        ),
        -1,
    )


def joint_position_tracking(env, asset_cfg: SceneEntityCfg, std: float = 0.3, command_name: str = "base_velocity"):
    """exp(-mean squared position error / std^2) over the selected joints; std in rad."""
    _check_std(std)
    position, _ = joint_errors(env, asset_cfg, command_name)
    return torch.exp(-position.square().mean(-1) / std**2)


def pelvis_height_tracking(env, std: float = 0.05, command_name: str = "base_velocity"):
    """exp(-error^2 / std^2) of the per-frame MPC pelvis height; std in m."""
    _check_std(std)
    return torch.exp(-pelvis_height_error(env, command_name).square() / std**2)


def torso_origin_height_tracking(env, target: float | None = 0.65, std: float = 0.03, command_name: str = "base_velocity"):
    """exp(-error^2 / std^2) for torso-origin height; ``None`` tracks the clip frame."""
    _check_std(std)
    return torch.exp(-torso_origin_height_error(env, target, command_name).square() / std**2)
