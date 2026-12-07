#!/usr/bin/env bash
set -euo pipefail

isaaclab_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace_root="$(dirname -- "$isaaclab_root")"
checkpoint="$isaaclab_root/logs/rsl_rl/g1_mpc_0650_08465_0650/2026-12-01_00-40-06/model_1499.pt"
motion="$workspace_root/wb_humanoid_mpc/generated_motions/g1_lip_0650_08465_0650_mpc.npz"

for file in "$checkpoint" "$motion"; do
    if [[ ! -f "$file" ]]; then
        printf 'Missing file: %s\n' "$file" >&2
        exit 1
    fi
done

cd "$isaaclab_root"
export HEADLESS=1
export CUDA_VISIBLE_DEVICES=0,1

exec uv run --no-sync python scripts/reinforcement_learning/train_multigpu.py \
    --num_gpus 2 \
    --task Isaac-Velocity-Flat-G1 \
    --rl_library rsl_rl \
    --num_envs 2048 \
    --max_iterations 500 \
    --logger tensorboard \
    --experiment_name g1_mpc_0650_08465_0650_online_hands_finetune \
    --checkpoint "$checkpoint" \
    presets=mpc_online_hands \
    "env.commands.base_velocity.motion_file=$motion" \
    "env.events.reset_mpc_clip_start.params.motion_file=$motion" \
    env.observations.policy.targets.params.torso_target=null \
    env.rewards.mpc_torso_origin_height.params.target=null \
    env.commands.hand_position.target_frame=world \
    env.commands.hand_position.orientation_frame=world
