"""The original reachability-map grid in XYZ and intrinsic XYZ Euler angles."""

import math


CARTESIAN_RESOLUTION = 0.05  # Metres.
ANGULAR_RESOLUTION = math.pi / 8  # Radians.
POSE_BOUNDS = (
    (-1.2, 1.2),
    (-0.6, 1.35),
    (-0.35, 2.1),
    (-math.pi, math.pi),
    (-math.pi / 2, math.pi / 2),
    (-math.pi, math.pi),
)
POSE_RESOLUTION = (CARTESIAN_RESOLUTION,) * 3 + (ANGULAR_RESOLUTION,) * 3
GRID_SHAPE = tuple(
    math.ceil((upper - lower) / step)
    for (lower, upper), step in zip(POSE_BOUNDS, POSE_RESOLUTION)
)


def voxel_centers(indices):
    """Convert floating-point bin indices to pose rows in the map's base frame."""
    first_center = indices.new_tensor(
        [lower + step / 2 for (lower, _), step in zip(POSE_BOUNDS, POSE_RESOLUTION)]
    )
    return indices * indices.new_tensor(POSE_RESOLUTION) + first_center
