"""Final-pose collision filtering with link-local boxes for the G1 arms and torso."""

from xml.etree import ElementTree

import pytorch_kinematics as pk
import torch
import trimesh

from g1_arm_setup import G1_URDF, TORSO_LINK


def _origin_transform(element, like):
    transform = torch.eye(4, dtype=like.dtype, device=like.device)
    origin = element.find("origin")
    if origin is not None:
        xyz = like.new_tensor([float(value) for value in origin.get("xyz", "0 0 0").split()])
        rpy = like.new_tensor([float(value) for value in origin.get("rpy", "0 0 0").split()])
        transform[:3, 3] = xyz
        transform[:3, :3] = pk.transforms.euler_angles_to_matrix(rpy.flip(0), "ZYX")
    return transform


def _geometry_box(element, like):
    pose = _origin_transform(element, like)
    geometry = element.find("geometry")
    mesh = geometry.find("mesh")
    cylinder = geometry.find("cylinder")
    if mesh is not None:
        filename = G1_URDF.parent / mesh.attrib["filename"]
        bounds = like.new_tensor(trimesh.load_mesh(filename, process=False).bounds)
        scale = like.new_tensor([float(value) for value in mesh.get("scale", "1 1 1").split()])
        pose[:3, 3] += pose[:3, :3] @ (bounds.mean(dim=0) * scale)
        half_size = 0.5 * (bounds[1] - bounds[0]) * scale.abs()
    elif cylinder is not None:
        radius = float(cylinder.attrib["radius"])
        half_size = like.new_tensor([radius, radius, 0.5 * float(cylinder.attrib["length"])])
    else:
        raise ValueError(f"Unsupported G1 collision geometry: {ElementTree.tostring(geometry)}")
    return pose, half_size


def _arm_boxes(side, chain, links, joints, like):
    boxes = []
    for name in chain.get_joint_parameter_names():
        link_name = joints[name].find("child").attrib["link"]
        for collision in links[link_name].findall("collision"):
            pose, half_size = _geometry_box(collision, like)
            boxes.append((link_name, pose, half_size))

    # The URDF has a visual mesh only for the rubber hand, fixed to the wrist.
    palm_joint = joints[f"{side}_hand_palm_joint"]
    wrist = palm_joint.find("parent").attrib["link"]
    hand = palm_joint.find("child").attrib["link"]
    hand_box, half_size = _geometry_box(links[hand].find("visual"), like)
    boxes.append((wrist, _origin_transform(palm_joint, like) @ hand_box, half_size))
    return boxes


def _boxes_overlap(moving, moving_sizes, fixed, fixed_sizes):
    """Test paired oriented boxes on the 15 separating axes."""
    moving_axes = moving[..., :3, :3].transpose(-1, -2)
    fixed_axes = fixed[..., :3, :3].transpose(-1, -2).expand_as(moving_axes)
    cross_axes = torch.linalg.cross(moving_axes.unsqueeze(-2), fixed_axes.unsqueeze(-3))
    axes = torch.cat((moving_axes, fixed_axes, cross_axes.flatten(-3, -2)), dim=-2)
    axis_lengths = axes.norm(dim=-1)
    axes = axes / axis_lengths.clamp_min(1e-6).unsqueeze(-1)

    offset = moving[..., :3, 3] - fixed[..., :3, 3]
    distance = (axes * offset.unsqueeze(-2)).sum(dim=-1).abs()
    moving_radius = ((axes @ moving_axes.transpose(-1, -2)).abs() * moving_sizes[:, None, :]).sum(dim=-1)
    fixed_radius = ((axes @ fixed_axes.transpose(-1, -2)).abs() * fixed_sizes[:, None, :]).sum(dim=-1)
    separated = (axis_lengths > 1e-6) & (distance > moving_radius + fixed_radius + 1e-6)
    return ~separated.any(dim=-1)


class G1CollisionFilter:
    """Check a reaching arm against the torso and the held arm in torso coordinates."""

    def __init__(self, setup):
        robot = ElementTree.parse(G1_URDF).getroot()
        links = {link.attrib["name"]: link for link in robot.findall("link")}
        joints = {joint.attrib["name"]: joint for joint in robot.findall("joint")}
        like = setup.right_joint_limits
        self.right_chain = setup.right_chain
        right_boxes = _arm_boxes("right", setup.right_chain, links, joints, like)
        left_boxes = _arm_boxes("left", setup.left_chain, links, joints, like)
        left_poses = setup.left_chain.forward_kinematics(setup.fixed_left_joints, end_only=False)
        obstacles = [
            (name, left_poses[name].get_matrix()[0] @ pose, half_size)
            for name, pose, half_size in left_boxes
        ]
        for collision in links[TORSO_LINK].findall("collision"):
            pose, half_size = _geometry_box(collision, like)
            obstacles.append((TORSO_LINK, pose, half_size))

        # The shoulder pitch link is directly attached to the torso.
        pairs = [
            (right, fixed)
            for right in right_boxes
            for fixed in obstacles
            if (right[0], fixed[0]) != ("right_shoulder_pitch_link", TORSO_LINK)
        ]
        self.right_links = tuple(right[0] for right, _ in pairs)
        self.right_box_poses = torch.stack([right[1] for right, _ in pairs])
        self.right_sizes = torch.stack([right[2] for right, _ in pairs])
        self.fixed_poses = torch.stack([fixed[1] for _, fixed in pairs])
        self.fixed_sizes = torch.stack([fixed[2] for _, fixed in pairs])

    def collision_free(self, joints):
        right_poses = self.right_chain.forward_kinematics(joints, end_only=False)
        link_poses = torch.stack([right_poses[name].get_matrix() for name in self.right_links], dim=1)
        moving = link_poses @ self.right_box_poses
        return ~_boxes_overlap(moving, self.right_sizes, self.fixed_poses, self.fixed_sizes).any(dim=-1)
