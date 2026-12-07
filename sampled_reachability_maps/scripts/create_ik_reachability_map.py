import argparse
import os
import gc
from datetime import datetime
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import math
import numpy as np
import torch
import pytorch_kinematics as pk

import time
import pdb

### Code to create a reachability map using pytorch inverse kinematics (GPU-based tensor calculations)


def wrist_targets_to_transforms(poses):
    """Pack torso-frame XYZ and intrinsic XYZ Euler angles into wrist transforms."""
    targets = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(len(poses), 1, 1)
    targets[:, :3, :3] = pk.transforms.euler_angles_to_matrix(poses[:, 3:], "XYZ")
    targets[:, :3, 3] = poses[:, :3]
    return targets


def wrist_pose_error_in_torso(targets, current):
    """Return torso-frame wrist position and rotation errors in metres and radians."""
    position_error = targets[:, :3, 3] - current[:, :3, 3]
    relative_rotation = targets[:, :3, :3] @ current[:, :3, :3].transpose(-1, -2)
    skew = 0.5 * (relative_rotation - relative_rotation.transpose(-1, -2))
    sine_axis = skew[:, [2, 0, 1], [1, 2, 0]]
    cosine = 0.5 * (relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    angle = torch.atan2(sine_axis.norm(dim=-1), cosine)
    rotation_error = sine_axis / torch.sinc(angle / math.pi).clamp_min(1e-6).unsqueeze(-1)

    # Near pi the skew part vanishes. Recover the axis from the symmetric part.
    symmetric = relative_rotation + relative_rotation.transpose(-1, -2)
    diagonal = symmetric.diagonal(dim1=-2, dim2=-1)
    axis_index = diagonal.argmax(dim=-1)
    axis = symmetric[torch.arange(len(targets), device=targets.device), axis_index]
    axis = axis - 2 * cosine.unsqueeze(-1) * torch.nn.functional.one_hot(axis_index, 3)
    axis = torch.nn.functional.normalize(axis, dim=-1)
    sign = torch.where((axis * sine_axis).sum(-1) < 0, -1, 1)
    rotation_error = torch.where(
        (cosine < -0.9999).unsqueeze(-1), axis * (sign * angle).unsqueeze(-1), rotation_error
    )
    return torch.cat((position_error, rotation_error), dim=-1)


G1_ITERATIONS = 100
G1_DAMPING = 1e-3
G1_STEP_SIZE = 0.3
G1_POSITION_TOLERANCE_M = 0.025
G1_ROTATION_TOLERANCE_DEG = 15
G1_DISTANCE_ROUNDOFF_M = 1e-6


def solve_g1_batch(chain, joint_limits, targets, initial_joints, iterations=G1_ITERATIONS):
    """Solve one batch from supplied joint guesses and return final pose errors."""
    lower, upper = joint_limits.unbind(dim=-1)
    joints = torch.clamp(initial_joints, min=lower, max=upper)
    regularization = G1_DAMPING * torch.eye(6, dtype=targets.dtype, device=targets.device)

    for _ in range(iterations):
        current = chain.forward_kinematics(joints).get_matrix()
        error = wrist_pose_error_in_torso(targets, current)
        jacobian = chain.jacobian(joints)
        jacobian_t = jacobian.transpose(-1, -2)
        correction = torch.linalg.solve(jacobian @ jacobian_t + regularization, error.unsqueeze(-1))
        joint_step = (jacobian_t @ correction).squeeze(-1)
        joints = torch.clamp(joints + G1_STEP_SIZE * joint_step, min=lower, max=upper)

    current = chain.forward_kinematics(joints).get_matrix()
    return joints, wrist_pose_error_in_torso(targets, current)


def solve_g1_collision_filtered_batch(setup, collision_filter, targets, attempts, generator=None):
    """Keep the first collision-free IK solution for each target."""
    lower, upper = setup.right_joint_limits.unbind(dim=-1)
    midpoint = (lower + upper) / 2
    solution_joints = targets.new_full((len(targets), len(lower)), math.nan)
    pose_reached = torch.zeros(len(targets), device=targets.device, dtype=torch.bool)
    valid = torch.zeros_like(pose_reached)

    for attempt in range(attempts):
        pending = (~valid).nonzero(as_tuple=True)[0]
        if pending.numel() == 0:
            break
        seeds = midpoint.expand(len(pending), -1)
        if attempt > 0:
            samples = torch.rand(seeds.shape, dtype=seeds.dtype, device=seeds.device, generator=generator)
            seeds = lower + samples * (upper - lower)
        joints, errors = solve_g1_batch(
            setup.right_chain, setup.right_joint_limits, targets[pending], seeds
        )
        within_limits = ((joints >= lower) & (joints <= upper)).all(dim=-1)
        converged = (
            within_limits
            & (errors[:, :3].norm(dim=-1) <= G1_POSITION_TOLERANCE_M)
            & (errors[:, 3:].norm(dim=-1) <= math.radians(G1_ROTATION_TOLERANCE_DEG))
        )
        reached = pending[converged]
        pose_reached[reached] = True
        if reached.numel() > 0:
            candidate_joints = joints[converged]
            clear = collision_filter.collision_free(candidate_joints)
            valid[reached[clear]] = True
            solution_joints[reached[clear]] = candidate_joints[clear]

    return solution_joints, pose_reached, valid


def _g1_targets_within_reach(setup, poses):
    # A target farther out than the wrist radius plus the IK tolerance cannot pass.
    threshold = setup.right_wrist_max_reach_m + G1_POSITION_TOLERANCE_M + G1_DISTANCE_ROUNDOFF_M
    shoulder = setup.right_shoulder_in_torso.to(poses)
    return (poses[:, :3] - shoulder).square().sum(dim=-1) <= threshold ** 2


def _g1_batch_report(setup, collision_filter, poses, attempts, start_index=0, generator=None):
    from g1_arm_setup import REACHING_WRIST_LINK, TORSO_LINK

    indices = _g1_targets_within_reach(setup, poses).nonzero(as_tuple=True)[0]
    pose_count = 0
    solutions = []
    if indices.numel():
        candidates = poses[indices]
        targets = wrist_targets_to_transforms(candidates.to(device=setup.right_chain.device))
        solution_joints, pose_reached, valid = solve_g1_collision_filtered_batch(
            setup, collision_filter, targets, attempts, generator=generator
        )
        pose_count = pose_reached.sum().item()
        valid_on_cpu = valid.cpu()
        solutions = [
            {
                "grid_index": start_index + index,
                "target_xyz_m": pose[:3],
                "target_rpy_rad": pose[3:],
                "joint_angles_rad": joints,
            }
            for index, pose, joints in zip(
                indices[valid_on_cpu].tolist(),
                candidates[valid_on_cpu].tolist(),
                solution_joints[valid].cpu().tolist(),
            )
        ]

    return {
        "targets_tested": len(poses),
        "targets_skipped_by_distance": len(poses) - indices.numel(),
        "pose_targets_reached": pose_count,
        "collision_free_targets": len(solutions),
        "target_frame": TORSO_LINK,
        "wrist_link": REACHING_WRIST_LINK,
        "orientation_convention": "intrinsic XYZ",
        "joint_names": setup.right_chain.get_joint_parameter_names(),
        "solutions": solutions,
    }


def _write_json_atomic(output, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _run_g1_batch(batch_size, attempts, output, device="cpu"):
    from g1_arm_setup import load_g1_arm_setup, right_wrist_target_batches_in_torso
    from g1_collision import G1CollisionFilter

    setup = load_g1_arm_setup(device=device)
    poses = next(right_wrist_target_batches_in_torso(batch_size))
    report = _g1_batch_report(setup, G1CollisionFilter(setup), poses, attempts)
    print(f"G1 first grid batch: {report['pose_targets_reached']}/{len(poses)} within both pose tolerances")
    print(f"Skipped before IK by distance: {report['targets_skipped_by_distance']} targets")
    print(f"Collision-free solutions: {report['collision_free_targets']}/{len(poses)} targets")
    if output is not None:
        _write_json_atomic(output, report)
        print(f"Wrote G1 results to {output}")


def _run_g1_sweep(directory, batch_size, attempts, max_batches, device="cpu"):
    import fcntl

    from g1_arm_setup import load_g1_arm_setup, right_wrist_target_batches_in_torso
    from g1_collision import G1CollisionFilter
    from reachability_grid import GRID_SHAPE, POSE_BOUNDS, POSE_RESOLUTION

    setup = load_g1_arm_setup(device=device)
    total = math.prod(GRID_SHAPE)
    settings = {
        "format_version": 2,
        "device": torch.device(device).type,
        "grid_shape": list(GRID_SHAPE),
        "grid_bounds": [list(bounds) for bounds in POSE_BOUNDS],
        "grid_resolution": list(POSE_RESOLUTION),
        "batch_size": batch_size,
        "fixed_left_joints_rad": setup.fixed_left_joints.tolist(),
        "right_joint_limits_rad": setup.right_joint_limits.tolist(),
        "right_shoulder_in_torso_m": setup.right_shoulder_in_torso.tolist(),
        "right_wrist_max_reach_m": setup.right_wrist_max_reach_m,
        "distance_roundoff_m": G1_DISTANCE_ROUNDOFF_M,
        "ik_attempts": attempts,
        "ik_iterations": G1_ITERATIONS,
        "ik_damping": G1_DAMPING,
        "ik_step_size": G1_STEP_SIZE,
        "position_tolerance_m": G1_POSITION_TOLERANCE_M,
        "rotation_tolerance_deg": G1_ROTATION_TOLERANCE_DEG,
        "seed": 0,
    }
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "run.json"
    with (directory / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            saved_settings = json.loads(manifest.read_text(encoding="utf-8"))
            saved_settings.setdefault("device", "cpu")
            if saved_settings != settings:
                raise ValueError("Saved sweep settings differ from the requested settings")
        else:
            if any(directory.glob("batch_*.json")):
                raise ValueError("Cannot resume from batch files without run.json")
            _write_json_atomic(manifest, settings)

        def batch_path(index):
            return directory / f"batch_{index:09d}.json"

        start = next((index for index in range(0, total, batch_size) if not batch_path(index).is_file()), total)
        print(f"G1 sweep starts at grid index {start} of {total} on {device}", flush=True)
        if start == total:
            return

        collision_filter = G1CollisionFilter(setup)
        generator = torch.Generator(device=device)
        completed = 0
        batches = right_wrist_target_batches_in_torso(batch_size, start_index=start)
        for index, poses in zip(range(start, total, batch_size), batches):
            output = batch_path(index)
            if output.is_file():
                continue
            generator.manual_seed(settings["seed"] + index)
            report = _g1_batch_report(setup, collision_filter, poses, attempts, index, generator)
            report["start_index"] = index
            report["end_index_exclusive"] = index + len(poses)
            _write_json_atomic(output, report)
            print(
                f"Saved indices {index}–{index + len(poses) - 1}: "
                f"{report['targets_skipped_by_distance']} skipped by distance, "
                f"{report['collision_free_targets']} collision-free",
                flush=True,
            )
            completed += 1
            if completed == max_batches:
                break


def _run_tiago():
    import h5py

    # Use CUDA if available
    if torch.cuda.is_available():
        d = "cuda"
        torch.cuda.empty_cache()
        print("[GPU MEMORY size in GiB]: " + str((torch.cuda.get_device_properties(0).total_memory-torch.cuda.memory_reserved(0))/1024**3))
    else:
        d = "cpu"
    dtype = torch.float32 # Choose float32 or 64 etc.


    ## Settings for the reachability map:
    robot_urdf = "tiago_dual.urdf"
    name_end_effector = "gripper_left_grasping_frame" # "arm_left_tool_link"
    name_base_link = "base_footprint"
    n_dof = 8 # Implied from the URDF and chosen links
    use_torso = False
    n_dof = 8 # Implied from the URDF and chosen links. 'use_torso=False' will reduce this by one in practice
    # Number of DOFs and joint limits
    joint_pos_min = torch.tensor([0.0, -1.1780972451, -1.1780972451, -0.785398163397, -0.392699081699, -2.09439510239, -1.41371669412, -2.09439510239], dtype=dtype, device=d)
    joint_pos_max = torch.tensor([+0.35, +1.57079632679, +1.57079632679, +3.92699081699, +2.35619449019, +2.09439510239, +1.41371669412, +2.09439510239], dtype=dtype, device=d)
    ## Build kinematic chain from URDF
    print("[Building kinematic chain from URDF...]:\n...\n...")
    chain = pk.build_serial_chain_from_urdf(open(robot_urdf).read(), name_end_effector)
    chain = chain.to(dtype=dtype, device=d)
    assert (len(chain.get_joint_parameter_names()) == n_dof), "Incorrect number of DOFs set"
    print("...\n...")
    # Map resolution
    angular_res = np.pi/8 # or 22.5 degrees per bin)
    r_lim = [-np.pi, np.pi] # NOTE: Using 'intrinsic' euler rotations in XYZ
    p_lim = [-np.pi/2, np.pi/2]
    yaw_lim = [-np.pi, np.pi]
    roll_bins = math.ceil((2*np.pi)/angular_res) # 16
    pitch_bins = math.ceil((np.pi)/angular_res)  # 8. Only half the bins needed (half elevation and full azimuth sufficient to cover sphere)
    yaw_bins = math.ceil((2*np.pi)/angular_res)  # 16
    cartesian_res = 0.05 # metres
    x_lim = [-1.2, 1.2] #[-1.0, 1.0] # min,max in metres (Set these as per your robot links)
    y_lim = [-0.6, 1.35]#[-0.4, 1.15]
    z_lim = [-0.35, 2.1]#[-0.15, 1.9]
    x_bins = math.ceil((x_lim[1] - x_lim[0])/cartesian_res)
    y_bins = math.ceil((y_lim[1] - y_lim[0])/cartesian_res)
    z_bins = math.ceil((z_lim[1] - z_lim[0])/cartesian_res)
    z_ind_offset = roll_bins*pitch_bins*yaw_bins
    ## IK settings:
    ik_pos_error_thres = 0.025 # metres
    ik_pos_sq_error_thresh = ik_pos_error_thres**2
    ik_ang_error_thresh = 0.2617994 # 15 degrees
    ik_ang_sq_error_thresh = ik_ang_error_thresh**2
    MAX_ITER   = 500
    DT         = torch.tensor([3e-1], dtype=dtype, device=d)
    damp_coeff = torch.tensor([1e-12], dtype=dtype, device=d)
    n_trials   = 15

    ## Create 6D reachability map tensor
    num_values = 6+2 # Values in every voxel. Reachability map will store the 6D pose + two values: 'Visitation Frequency' and 'Manipulability'
    # NOTE: For now we use an existing fk reach map and load the voxels
    with open(os.getcwd()+'/../maps/gripper_left/filt_reach_map_gripper_left_grasping_frame_torso_False_0.05_2022-08-28-19-59-12.pkl','rb') as f:
        reach_map = pickle.load(f)
        nonzero_rows = np.abs(reach_map).sum(axis=1) > 0
        reach_map = reach_map[nonzero_rows] # Remove zero rows if they exist
        num_voxels = reach_map.shape[0]
        reach_map[:,6:8] = 0.0 # keep the voxel poses but set the scores to zeros
        reach_map = torch.tensor(reach_map, dtype=dtype)
        print("[Loaded existing FK reach map: filt_reach_map_gripper_left_grasping_frame_torso_False_0.05_2022-08-28-19-59-12.pkl]")
        print("[Number of 6D Voxels]: " + str(num_voxels))
    # For speed, also create/load the inverse transforms of the voxels since we need these for error calculations
    with open(os.getcwd()+'/../maps/gripper_left/inv_filt_reach_map_gripper_left_grasping_frame_torso_False_0.05_2022-08-28-19-59-12.pkl','rb') as f:
        inv_transfs = pickle.load(f)["inv_transf_batch"] # this is already a torch tensor
    gc.collect()
    # num_voxels = x_bins*y_bins*z_bins*roll_bins*pitch_bins*yaw_bins
    # reach_map = np.zeros((num_voxels,num_values), dtype=dtype)
    # print("[Number of 6D Voxels possible (Based on resolution settings)]: " + str(num_voxels))
    # Full path and file name to save
    reach_map_file_path = os.getcwd()+'/../maps/'
    reach_map_file_name = 'IK_reach_map_'+str(name_end_effector)+'_torso_'+str(use_torso)+'_'+str(cartesian_res)+'_'+datetime.now().strftime('%Y-%m-%d-%H-%M-%S')


    ## Create segments of the map (as per GPU memory limitations):
    num_segments = 9 # NOTE: Tweak this paramter based on GPU Memory available
    N_ik_loop = int(math.ceil(num_voxels/num_segments))
    sampling_distr = torch.distributions.uniform.Uniform(joint_pos_min, joint_pos_max) # For sampling joints within limits

    ## Compute
    print("[Starting IK calculations...]")
    print("[Number of loops (map segments) is: "+str(num_segments)+"]")
    print(f"[Number of IK iterations, retries is: {MAX_ITER},{n_trials}]")
    print(f"[Will save file named: \'{reach_map_file_name}\' at path: \'{reach_map_file_path}\']")
    print_time_est = True
    t0 = time.perf_counter()
    for seg in range(num_segments):
        # Get reach_map segment and get it's inverse transform for calculation
        inv_transfs_batch = inv_transfs[seg*N_ik_loop:(seg+1)*N_ik_loop].to(device=d)

        for trial in range(n_trials):
            # Sample start joint config
            th_batch = sampling_distr.sample([N_ik_loop])
            if not use_torso:
                # Set torso joint pos to zero
                th_batch[:,0] = torch.tensor(0.0,dtype=dtype,device=d)
            for iter in range(MAX_ITER):
                loop_t0 = time.perf_counter()

                ee_transf_batch = chain.forward_kinematics(th_batch).get_matrix()
                torch.cuda.empty_cache() # Keep clearing cache to get rid of redundant variables
                transf_des_to_curr = torch.transpose(torch.bmm(inv_transfs_batch,ee_transf_batch),1,2) # batch of transfs (desired pose to current pose)
                log_err_batch = pk.transforms.se3.se3_log_map(transf_des_to_curr, eps=0.005) # se3_log function expects transposed transform

                # Calc Jacobian
                J = chain.jacobian(th_batch)
                if not use_torso:
                    # Exclude torso joint jacobian
                    J = J[:,:,1:] # Excluding first (torso) joint
                torch.cuda.empty_cache()

                # Calculate change in joint position: v = - J.T.dot(torch.linalg.solve(J.dot(J.T) + damp * np.eye(6), err))
                pseudoInv_times_err = torch.linalg.solve(torch.bmm(J,torch.transpose(J,1,2)) + (damp_coeff * torch.eye(6,device=d)), log_err_batch)
                v = -torch.squeeze(torch.bmm(torch.transpose(J,1,2),torch.unsqueeze(pseudoInv_times_err,dim=2)))
                if not use_torso:
                    # Add zero torso velocity
                    v = torch.hstack(( torch.zeros((v.shape[0],1),dtype=dtype,device=d) , v ))
                th_batch = th_batch + (v*DT)
                # Clip joints to within joint limits
                th_batch = torch.max(torch.min(th_batch, joint_pos_max), joint_pos_min)
                del v, pseudoInv_times_err, transf_des_to_curr, ee_transf_batch
                torch.cuda.empty_cache()

                # Print loop computation time
                if(print_time_est):
                    t_comp = time.perf_counter() - loop_t0
                    print("IK iteration comp time = {0:.9e}s".format(t_comp))
                    tot_hours = t_comp*MAX_ITER*n_trials*num_segments/3600
                    print(f"Estimated total completion time is: {tot_hours} hours ")
                    print_time_est = False

            # Check for IK success i.e. error is less than threshold
            success_mask = (log_err_batch[:,0:3].pow(2).sum(dim=1) < ik_pos_sq_error_thresh) & (log_err_batch[:,3:6].pow(2).sum(dim=1) < ik_ang_sq_error_thresh)

            # Calculate score (Manipulability) and copy to CPU
            M = torch.det(J[success_mask] @ torch.transpose(J[success_mask],1,2)).cpu() # Yoshikawa manipulability measure
            del th_batch, J, log_err_batch
            torch.cuda.empty_cache()

            # Add Visitation and (Average) Manipulability to Reachability Map
            reach_map_seg = reach_map[seg*N_ik_loop:(seg+1)*N_ik_loop]
            reach_map_seg[success_mask,-1] *= reach_map_seg[success_mask,-2] # Accumulate Manipulability. M*Visitation Frequency
            reach_map_seg[success_mask,-1] += M # Add the new M
            reach_map_seg[success_mask,-2] += 1 # Increment Visitation Frequency
            reach_map_seg[success_mask,-1] /= reach_map_seg[success_mask,-2] # divide to get the average
            torch.cuda.empty_cache()


    # Save reachability map to file (as numpy pkl)
    nonzero_scores = torch.abs(reach_map[:,6:]).sum(dim=1) > 0
    reach_map_nonzero = reach_map[nonzero_scores].numpy()

    with open(reach_map_file_path+reach_map_file_name+'.pkl', 'wb') as f:
        pickle.dump(reach_map_nonzero,f) # Save only non-zero entries
        # pickle.dump(reach_map,f) # Optional: Save full map to add entries to it later

    # Accumulate 6D voxel scores into 3D sphere scores (for visualization)
    Manip_scaling = 500
    indx = 0
    first = True
    while(indx < reach_map_nonzero.shape[0]):
        sphere_3d = reach_map_nonzero[indx][:3]
        # Count num_repetitions of current 3D sphere (in the next z_ind_offset subarray)
        num_repetitions = (reach_map_nonzero[indx:indx+z_ind_offset][:,:3] == sphere_3d).all(axis=1).sum().astype(dtype=np.int16)
        # Store sphere and average manipulability as the score. (Also, scale by a factor)
        Manip_avg = reach_map_nonzero[indx:indx+num_repetitions, 7].mean()*Manip_scaling
        if first:
            first = False
            sphere_array = np.append(reach_map_nonzero[indx][:3], Manip_avg)
            # sphere_array = np.append(reach_map_nonzero[indx][:3], num_repetitions) # Optional: Use num_repetitions as score instead
            pose_array = np.append(reach_map_nonzero[0,:6], np.array([0., 0., 0., 1.])).astype(np.single) # dummy value
        else:
            sphere_array = np.vstack((sphere_array, np.append(reach_map_nonzero[indx][:3], Manip_avg)))
            # sphere_array = np.vstack((sphere_array, np.append(reach_map_nonzero[indx][:3], num_repetitions)))  # Optional: Use num_repetitions as score instead
            pose_array = np.vstack((pose_array, np.append(reach_map_nonzero[indx,:6], np.array([0., 0., 0., 1.])).astype(np.single))) # dummy value
        indx += num_repetitions
    # Save 3D map as hdf5 (Mimic reuleux data structure)
    with h5py.File(reach_map_file_path+"3D_"+reach_map_file_name+".h5", 'w') as f:
        sphereGroup = f.create_group('/Spheres')
        sphereDat = sphereGroup.create_dataset('sphere_dataset', data=sphere_array)
        sphereDat.attrs.create('Resolution', data=cartesian_res)
        # (Optional) Save all the 6D poses in each 3D sphere. Currently only dummy pose values (10 dimensional)
        poseGroup = f.create_group('/Poses')
        poseDat = poseGroup.create_dataset('poses_dataset', dtype=float, data=pose_array)


def _parse_g1_device(value):
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as error:
        raise argparse.ArgumentTypeError("Use cpu, cuda, or cuda:N") from error
    if device.type == "cpu" and device.index is None:
        return device
    if device.type != "cuda":
        raise argparse.ArgumentTypeError("Use cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise argparse.ArgumentTypeError("CUDA is unavailable in this Python environment")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise argparse.ArgumentTypeError(f"CUDA device {device.index} is unavailable")
    if device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Tiago map or solve G1 grid batches.")
    parser.add_argument("--g1-batch-size", type=int, help="Number of targets per G1 batch.")
    parser.add_argument("--g1-attempts", type=int, default=4, help="Maximum IK attempts per G1 target.")
    parser.add_argument("--g1-output", type=Path, help="Write one G1 batch to this JSON file.")
    parser.add_argument("--g1-sweep-dir", type=Path, help="Create or resume a G1 sweep in this maps subdirectory.")
    parser.add_argument("--g1-max-batches", type=int, help="Limit the number of new sweep batches this invocation.")

    parser.add_argument("--g1-device", type=_parse_g1_device, help="G1 IK device: cpu (default), cuda, or cuda:N.")
    args = parser.parse_args()
    g1_device = args.g1_device or torch.device("cpu")
    if args.g1_device is not None and args.g1_sweep_dir is None and args.g1_batch_size is None:
        parser.error("--g1-device requires --g1-sweep-dir or --g1-batch-size")
    if args.g1_batch_size is not None and args.g1_batch_size <= 0:
        parser.error("--g1-batch-size must be positive")
    if args.g1_sweep_dir is not None or args.g1_batch_size is not None:
        if args.g1_attempts <= 0:
            parser.error("--g1-attempts must be positive")
    if args.g1_max_batches is not None and (args.g1_sweep_dir is None or args.g1_max_batches <= 0):
        parser.error("--g1-max-batches must be positive and requires --g1-sweep-dir")

    if args.g1_sweep_dir is not None:
        if args.g1_output is not None:
            parser.error("--g1-output is for one-batch runs")
        directory = args.g1_sweep_dir.resolve()
        maps = Path(__file__).resolve().parents[1] / "maps"
        if maps not in directory.parents:
            parser.error("--g1-sweep-dir must be a subdirectory of sampled_reachability_maps/maps")
        try:
            _run_g1_sweep(
                directory, args.g1_batch_size or 8192, args.g1_attempts, args.g1_max_batches, g1_device
            )
        except (ValueError, OSError) as error:
            parser.exit(1, f"G1 sweep: {error}\n")
    elif args.g1_batch_size is not None:
        _run_g1_batch(args.g1_batch_size, args.g1_attempts, args.g1_output, g1_device)
    elif args.g1_output is not None:
        parser.error("--g1-output requires --g1-batch-size")
    else:
        _run_tiago()
