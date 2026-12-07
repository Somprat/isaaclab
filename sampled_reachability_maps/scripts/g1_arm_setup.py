"""Set up G1's held left arm and reaching right arm in the torso frame."""

from dataclasses import dataclass
from math import hypot, prod
from pathlib import Path

import pytorch_kinematics as pk
import torch
from pytorch_kinematics.urdf_parser_py.urdf import URDF

from reachability_grid import GRID_SHAPE, voxel_centers


G1_URDF = (
    Path(__file__).resolve().parents[2]
    / "general-lowbody/sim2sim/mujoco/g1_description/g1_29dof_rev_1_0.urdf"
)
TORSO_LINK = "torso_link"
FIXED_WRIST_LINK = "left_wrist_yaw_link"
REACHING_WRIST_LINK = "right_wrist_yaw_link"

# A forward reach with a bent elbow and the upper arm slightly out to the side.
FIXED_LEFT_JOINTS_RAD = {
    "left_shoulder_pitch_joint": -0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.1,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
}


@dataclass
class G1ArmSetup:
    left_chain: pk.SerialChain
    right_chain: pk.SerialChain
    left_joint_limits: torch.Tensor  # Shape (7, 2), lower and upper in radians.
    right_joint_limits: torch.Tensor
    fixed_left_joints: torch.Tensor
    fixed_left_wrist_in_torso: torch.Tensor  # Shape (4, 4).
    right_shoulder_in_torso: torch.Tensor  # Shape (3,).
    right_wrist_max_reach_m: float


def _joint_limits(robot: URDF, chain: pk.SerialChain) -> torch.Tensor:
    names = chain.get_joint_parameter_names()
    if len(names) != 7:
        raise ValueError(f"Expected seven G1 arm joints, got {names}")
    limits = [robot.joint_map[name].limit for name in names]
    return torch.tensor([(limit.lower, limit.upper) for limit in limits], dtype=chain.dtype, device=chain.device)


def _right_wrist_reach_bound(robot: URDF):
    """Return the shoulder center and an upper bound on wrist distance from it."""
    names = robot.get_chain(TORSO_LINK, REACHING_WRIST_LINK, links=False)
    joints = [robot.joint_map[name] for name in names]
    if any(joint.type not in ("revolute", "continuous", "fixed") for joint in joints):
        raise ValueError("The G1 reach bound requires rotary or fixed arm joints")

    translations = [
        joint.origin.xyz if joint.origin is not None else (0.0, 0.0, 0.0)
        for joint in joints
    ]
    wrist_origin = robot.link_map[REACHING_WRIST_LINK].origin
    if wrist_origin is not None:
        translations.append(wrist_origin.xyz)
    # A rotation changes each downstream offset's direction, but preserves its length.
    shoulder, *downstream = translations
    return shoulder, sum(hypot(*offset) for offset in downstream)


def load_g1_arm_setup(device="cpu") -> G1ArmSetup:
    urdf = G1_URDF.read_text()
    robot = URDF.from_xml_string(urdf)
    left_chain = pk.build_serial_chain_from_urdf(urdf, FIXED_WRIST_LINK, TORSO_LINK)
    right_chain = pk.build_serial_chain_from_urdf(urdf, REACHING_WRIST_LINK, TORSO_LINK)
    left_chain.to(device=device)
    right_chain.to(device=device)
    left_limits = _joint_limits(robot, left_chain)
    right_limits = _joint_limits(robot, right_chain)

    fixed_left_joints = left_limits.new_tensor(
        [FIXED_LEFT_JOINTS_RAD[name] for name in left_chain.get_joint_parameter_names()]
    )
    if not ((left_limits[:, 0] <= fixed_left_joints) & (fixed_left_joints <= left_limits[:, 1])).all():
        raise ValueError("The fixed left pose exceeds the G1 URDF joint limits")
    fixed_left_wrist = left_chain.forward_kinematics(fixed_left_joints).get_matrix()[0]
    shoulder, max_reach = _right_wrist_reach_bound(robot)
    return G1ArmSetup(
        left_chain, right_chain, left_limits, right_limits, fixed_left_joints, fixed_left_wrist,
        torch.tensor(shoulder, dtype=right_limits.dtype), max_reach,
    )


def right_wrist_target_batches_in_torso(batch_size: int = 8192, start_index: int = 0):
    """Yield right-wrist targets as [x, y, z, roll, pitch, yaw] in torso_link.

    Positions are in metres and angles use intrinsic XYZ in radians. Grid
    indices follow the original map order, with yaw varying fastest.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    target_count = prod(GRID_SHAPE)
    if not 0 <= start_index <= target_count:
        raise ValueError("start_index must be within the grid")
    axis_sizes = torch.tensor(GRID_SHAPE)
    strides = torch.tensor([prod(GRID_SHAPE[axis + 1:]) for axis in range(len(GRID_SHAPE))])
    for start in range(start_index, target_count, batch_size):
        indices = torch.arange(start, min(start + batch_size, target_count))[:, None]
        bin_indices = (indices // strides) % axis_sizes
        yield voxel_centers(bin_indices.to(torch.float32))


if __name__ == "__main__":
    setup = load_g1_arm_setup()
    x, y, z = setup.fixed_left_wrist_in_torso[:3, 3].tolist()
    print(f"Fixed {FIXED_WRIST_LINK} in {TORSO_LINK} (m): ({x:.4f}, {y:.4f}, {z:.4f})")
    print(f"Reaching {REACHING_WRIST_LINK} joint limits (rad):")
    for name, (lower, upper) in zip(setup.right_chain.get_joint_parameter_names(), setup.right_joint_limits.tolist()):
        print(f"  {name}: [{lower:.4f}, {upper:.4f}]")
    first_target = next(right_wrist_target_batches_in_torso())[0]
    print(f"Grid for {REACHING_WRIST_LINK} in {TORSO_LINK}: {prod(GRID_SHAPE):,} targets")
    print(f"First target (m, rad): {first_target.tolist()}")
