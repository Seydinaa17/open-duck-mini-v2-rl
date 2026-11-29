"""Short smoke-test training run for Open Duck Mini v2.

Reuses the upstream runner but overrides a few PPO settings so the run
fits on a 6 GB GPU. Edit the constants below, then press Run.
"""

import os

# Let JAX grow GPU memory as needed instead of grabbing most of it,
# so nvidia-smi shows the real usage.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = REPO_ROOT / "upstream" / "Open_Duck_Playground"
OUTPUT_DIR = REPO_ROOT / "runs" / "smoke_test"

# ---- settings you can change ----
TASK = "flat_terrain"
NUM_TIMESTEPS = 1_000_000
NUM_ENVS = 1024
BATCH_SIZE = 128
NUM_MINIBATCHES = 8
NUM_EVALS = 3
# BATCH_SIZE * NUM_MINIBATCHES must equal NUM_ENVS
assert BATCH_SIZE * NUM_MINIBATCHES == NUM_ENVS

# The upstream code expects to run from its own folder.
os.chdir(UPSTREAM)

from mujoco_playground.config import locomotion_params

_original = locomotion_params.brax_ppo_config


def _patched(env_name):
    cfg = _original(env_name)
    cfg.num_envs = NUM_ENVS
    cfg.batch_size = BATCH_SIZE
    cfg.num_minibatches = NUM_MINIBATCHES
    cfg.num_evals = NUM_EVALS
    return cfg


locomotion_params.brax_ppo_config = _patched

from playground.open_duck_mini_v2.runner import OpenDuckMiniV2Runner

args = argparse.Namespace(
    output_dir=str(OUTPUT_DIR),
    num_timesteps=NUM_TIMESTEPS,
    env="joystick",
    task=TASK,
    restore_checkpoint_path=None,
)
OpenDuckMiniV2Runner(args).train()
