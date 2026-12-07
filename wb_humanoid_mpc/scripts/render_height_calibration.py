"""Render the posture in a height-calibration JSON to a PNG (exact joint placement, no physics)."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import imageio.v2 as imageio
import mujoco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())

    model_path = Path(__file__).resolve().parents[1] / 'robot_models/unitree_g1/g1_description/urdf/g1_29dof.xml'
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    x, y, z, yaw, pitch, roll = calibration['base_pose_xyz_yaw_pitch_roll']
    data.qpos[:3] = x, y, z
    mujoco.mju_euler2Quat(data.qpos[3:7], [yaw, pitch, roll], 'zyx')  # Lowercase: intrinsic, Rz(yaw) Ry(pitch) Rx(roll).
    for name, position in zip(calibration['joint_names'], calibration['joint_pos'], strict=True):
        data.qpos[model.joint(name).qposadr[0]] = position
    mujoco.mj_forward(model, data)  # Set the saved pose; do not integrate physics.

    camera = mujoco.MjvCamera()
    camera.distance = 3.0
    camera.azimuth = 135
    camera.elevation = -15
    camera.lookat[:] = x, y, 0.65
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera)
        imageio.imwrite(args.output, renderer.render())
    print(f"status={calibration['status']} torso_link z={data.body('torso_link').xpos[2]:.6f} m "
          f"(JSON {calibration['measured_torso_origin_height']:.6f} m) saved {args.output}")


if __name__ == '__main__':
    main()
