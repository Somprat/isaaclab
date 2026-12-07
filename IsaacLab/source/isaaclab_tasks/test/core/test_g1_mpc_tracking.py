# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MPC clip targets: MPC-only foot/CoM/contact fields, reset alignment and soft tracking terms."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.core.velocity.mdp import lipm_mdp, mpc_mdp
from isaaclab_tasks.core.velocity.mdp.mpc_commands import MpcMotionCommand, MpcMotionCommandCfg
from isaaclab_tasks.core.velocity.mdp.mpc_lip_motion import MpcLipMotionLibrary
from isaaclab_tasks.utils import resolve_task_config

JOINTS = ["left_knee_joint", "waist_yaw_joint", "left_elbow_joint", "right_hip_pitch_joint"]
BODIES = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "torso_link"]


@pytest.fixture
def clip(tmp_path):
    """Pelvis, ankles and CoM move +X at 1 m/s; LIP fields deliberately disagree with MPC."""
    path = tmp_path / "mpc.npz"
    n, fps = 6, 10.0
    t = np.arange(n) / fps
    pos = np.zeros((n, 4, 3))
    pos[:, :, 0] = t[:, None]
    pos[:, 0] += [0.5, 0.2, 0.6]
    pos[:, 1, 1:] = [0.1, 0.035]
    pos[:, 2, 1:] = [-0.1, 0.035]
    pos[:, 3] += [0.5, 0.2, 0.65]
    lin_vel = np.zeros_like(pos)
    lin_vel[..., 0] = 1
    quat = np.zeros((n, 4, 4))
    quat[..., 0] = 1  # wxyz identity
    np.savez(
        path,
        joint_names=JOINTS,
        body_names=BODIES,
        contact_names=["foot_l_contact", "foot_r_contact"],
        fps=[fps],
        joint_pos=np.tile(np.arange(n)[:, None] * 0.1, (1, 4)),
        joint_vel=np.ones((n, 4)),
        body_pos_w=pos,
        body_quat_w=quat,
        body_lin_vel_w=lin_vel,
        body_ang_vel_w=np.zeros_like(pos),
        com_pos_w=np.column_stack((t, np.zeros(n), np.full(n, 0.55))),
        contact_flags=[[1, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]],
        lip_contact=np.zeros((n, 2)),
        lip_foot_pos_w=np.full((n, 2, 3), 5.0),
    )
    return path


@pytest.fixture
def env():
    num_envs = 2

    def wrap(value):
        return SimpleNamespace(torch=torch.tensor(value, dtype=torch.float32).repeat(num_envs, *[1] * np.ndim(value)))

    identity = [0.0, 0.0, 0.0, 1.0]
    data = SimpleNamespace(
        root_quat_w=wrap(identity),
        body_pos_w=wrap([[10.1, 20.0, 2.6], [9.6, 19.9, 2.035], [9.6, 19.7, 2.035], [10.1, 20.0, 2.65]]),
        body_quat_w=wrap([identity] * 4),
        body_link_quat_w=wrap([identity] * 4),
        body_link_lin_vel_w=wrap([[1.0, 0.0, 0.0]] * 4),
        body_link_ang_vel_w=wrap([[0.0, 0.0, 0.0]] * 4),
        body_mass=wrap([1.0, 1.0, 1.0, 1.0]),
        body_com_pos_w=wrap([[9.6, 19.8, 2.55]] * 4),
        body_com_lin_vel_w=wrap([[1.0, 0.0, 0.0]] * 4),
        joint_pos=wrap([0.1, 0.1, 100.0, 0.1]),
        joint_vel=wrap([1.0, 1.0, 100.0, 1.0]),
    )
    robot = SimpleNamespace(data=data, body_names=BODIES, joint_names=JOINTS)
    sensor = SimpleNamespace(
        body_names=BODIES, data=SimpleNamespace(net_forces_w=wrap([[0, 0, 0.0], [0, 0, 50.0], [0, 0, 0], [0, 0, 0]]))
    )

    class Scene(dict):
        env_origins = torch.tensor([[10.0, 20.0, 2.0]]).repeat(num_envs, 1)

    return SimpleNamespace(
        scene=Scene(robot=robot, contact_forces=sensor),
        num_envs=num_envs,
        device="cpu",
        step_dt=0.1,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        sim=SimpleNamespace(is_playing=lambda: True),
    )


def test_library_uses_mpc_feet_com_and_contacts_not_lip(clip):
    library = MpcLipMotionLibrary(str(clip), JOINTS, ["pelvis"], "cpu")
    sample = library.sample(torch.zeros(2, dtype=torch.long), torch.tensor([0.0, 0.15]))
    # Contact point = ankle origin + (0.035, 0, -0.035) in the ankle frame.
    torch.testing.assert_close(sample["mpc_foot_pos_w"][0], torch.tensor([[0.035, 0.1, 0.0], [0.035, -0.1, 0.0]]))
    torch.testing.assert_close(sample["mpc_foot_vel_w"][1], torch.tensor([[1.0, 0.0, 0.0]] * 2))
    torch.testing.assert_close(sample["mpc_com_vel_w"][1], torch.tensor([1.0, 0.0, 0.0]))
    assert sample["mpc_contact"].tolist() == [[True, True], [True, False]]
    # Left-only onsets of the MPC flags are rows 1, 3, 5.
    torch.testing.assert_close(sample["phase"], torch.tensor([-np.pi, 0.5 * np.pi], dtype=torch.float32))
    assert not any(name.startswith("lip_") for name in sample)


def test_command_alignment_observations_and_soft_rewards(clip, env):
    command = MpcMotionCommand(MpcMotionCommandCfg(motion_file=str(clip)), env)
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    command.reset(torch.arange(2))
    ref = command.reference
    # One control step ahead (row 1), shifted so clip row-0 pelvis xy lands on the env origin.
    torch.testing.assert_close(ref["pelvis_pos"][0], torch.tensor([10.1, 20.0, 2.6]))
    torch.testing.assert_close(ref["com_pos"][0], torch.tensor([9.6, 19.8, 2.55]))
    torch.testing.assert_close(ref["foot_pos"][0, 0], torch.tensor([9.635, 19.9, 2.0]))
    assert ref["support_mask"][0].tolist() == [True, False]
    torch.testing.assert_close(command.command[0], torch.tensor([1.0, 0.0, 0.0]))

    joints = SceneEntityCfg("robot", joint_names=mpc_mdp.LOWER_BODY_JOINTS)
    joints.joint_ids = [0, 1, 3]  # resolved lower-body/waist columns; elbow excluded
    env.scene["robot"].data.joint_pos.torch[1, 0] += 0.3
    targets = mpc_mdp.mpc_targets(env, joints)
    assert targets.shape == (2, 2 * 3 + 18)
    torch.testing.assert_close(targets[:, :3], torch.tensor([[0.0, 0.0, 0.0], [-0.3, 0.0, 0.0]]))
    torch.testing.assert_close(targets[:, 6:8], torch.zeros(2, 2), atol=1e-6, rtol=0)  # pelvis, torso height errors
    # Arm joints with large errors do not affect joint imitation.
    torch.testing.assert_close(
        mpc_mdp.joint_position_tracking(env, joints, std=0.3),
        torch.tensor([1.0, np.exp(-1 / 3)], dtype=torch.float32),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(mpc_mdp.torso_origin_height_tracking(env), torch.ones(2), atol=1e-6, rtol=0)
    env.scene["robot"].data.body_pos_w.torch[1, 3, 2] -= 0.03
    torch.testing.assert_close(mpc_mdp.mpc_targets(env, joints)[:, 7], torch.tensor([0.0, 0.03]), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        mpc_mdp.torso_origin_height_tracking(env, std=0.03),
        torch.tensor([1.0, np.exp(-1)], dtype=torch.float32),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(mpc_mdp.pelvis_height_tracking(env), torch.ones(2), atol=1e-6, rtol=0)
    # Existing LIPM-form terms read the MPC targets.
    torch.testing.assert_close(lipm_mdp.support_tracking(env), torch.ones(2))
    torch.testing.assert_close(lipm_mdp.com_position_tracking(env), torch.ones(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(lipm_mdp.foot_horizontal_position_tracking(env), torch.ones(2), atol=1e-6, rtol=0)

    env.episode_length_buf[:] = 1
    command.compute(env.step_dt)
    torch.testing.assert_close(ref["pelvis_pos"][:, 0], torch.tensor([10.2, 10.2]))
    env.episode_length_buf[:] = 5
    assert lipm_mdp.reference_finished(env).all()


def test_mpc_lip_preset_uses_mpc_command_and_weights():
    cfg, _ = resolve_task_config("Isaac-Velocity-Flat-G1", "rsl_rl_cfg_entry_point", overrides=["presets=mpc_lip"])
    assert isinstance(cfg.commands.base_velocity, MpcMotionCommandCfg)
    assert cfg.events.reset_mpc_clip_start.params["motion_file"] == cfg.commands.base_velocity.motion_file
    rewards = cfg.rewards
    assert rewards.mpc_torso_origin_height.weight > rewards.mpc_pelvis_height.weight
    assert rewards.mpc_torso_origin_height.weight > rewards.mpc_lower_body_joints.weight
    for name in ("lipm_support", "lipm_swing_height", "lipm_stance_slide", "torso_upright", "flat_orientation_l2"):
        assert getattr(rewards, name) is not None
    tracked = rewards.mpc_lower_body_joints.params["asset_cfg"].joint_names
    assert tracked == cfg.observations.policy.targets.params["asset_cfg"].joint_names
    target = rewards.mpc_torso_origin_height.params["target"]
    assert cfg.observations.policy.targets.params["torso_target"] == target == 0.65
    assert not any("shoulder" in name or "elbow" in name or "wrist" in name for name in tracked)


def test_mpc_lip_default_pose_and_agent_start_at_clip_row_zero():
    cfg, agent = resolve_task_config("Isaac-Velocity-Flat-G1", "rsl_rl_cfg_entry_point", overrides=["presets=mpc_lip"])
    assert agent.init_at_random_ep_len is False
    assert agent.experiment_name == "g1_mpc_0650"
    joint_pos = cfg.scene.robot.init_state.joint_pos
    path = Path(cfg.commands.base_velocity.motion_file)
    if path.is_file():
        with np.load(path) as data:
            names = data["joint_names"].astype(str).tolist()
            for name, value in joint_pos.items():
                assert value == pytest.approx(data["joint_pos"][0, names.index(name)], abs=1e-6)
    assert not any("shoulder" in name or "elbow" in name or "wrist" in name for name in joint_pos)
    # Other presets keep the tall default pose and the random episode start.
    lipm_cfg, lipm_agent = resolve_task_config(
        "Isaac-Velocity-Flat-G1", "rsl_rl_cfg_entry_point", overrides=["presets=lipm"]
    )
    assert lipm_cfg.scene.robot.init_state.joint_pos[".*_knee_joint"] == 0.30
    assert lipm_agent.init_at_random_ep_len is True
    assert lipm_agent.experiment_name == "g1_flat"
