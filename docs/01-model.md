# Stage 1: model and environment

## Robot (from scripts/inspect_model.py)
- Physics timestep: 0.002 s (500 Hz)
- 14 actuated joints: 5 per leg (hip yaw, hip roll, hip pitch, knee,
  ankle) and 4 head/neck joints (neck pitch, head pitch, head yaw,
  head roll)
- Floating base: nq = 21 (7 + 14), nv = 20 (6 + 14)
- 1 stored keyframe in the scene file
- Variants in the repo: with and without backlash, flat and rough terrain

## Environment
(to fill in later from joystick.py)

## Training setup
- Entry point: playground/open_duck_mini_v2/runner.py
- Options: --env, --task, --num_timesteps (default 150M),
  --output_dir, --restore_checkpoint_path
- Imitation reward is on in joystick.py and off in standing.py
- JAX sees the GPU (CudaDevice) on an RTX 3060
