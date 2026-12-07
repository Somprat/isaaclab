#!/usr/bin/env bash
set -euo pipefail

isaaclab_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace_root="$(dirname -- "$isaaclab_root")"
motion="$workspace_root/wb_humanoid_mpc/generated_motions/g1_lip_0650_0820_0650_mpc.npz"

if [[ ! -f "$motion" ]]; then
    printf 'Missing file: %s\n' "$motion" >&2
    exit 1
fi

cd "$isaaclab_root"
export HEADLESS=1
export CUDA_VISIBLE_DEVICES=0,1

# Same settings as g1_mpc_0650_08465_0650/2026-12-01_00-40-06, with the 0.65 -> 0.82 -> 0.65 m clip.
# The preset now defaults to a 26 s episode cap; that run used 20 s (the 18.8 s clip ends each episode first).
exec uv run --no-sync python scripts/reinforcement_learning/train_multigpu.py \
    --num_gpus 2 \
    --task Isaac-Velocity-Flat-G1 \
    --rl_library rsl_rl \
    --num_envs 2048 \
    --max_iterations 1500 \
    --logger tensorboard \
    --experiment_name g1_mpc_0650_0820_0650 \
    presets=mpc_height \
    "env.commands.base_velocity.motion_file=$motion" \
    "env.events.reset_mpc_clip_start.params.motion_file=$motion" \
    env.episode_length_s=20.0
