# Stage 1b: environment setup fixes

## Problem 1: wrong playground version
The upstream pyproject.toml says `playground>=0.0.3` with no upper
limit, so uv installed 1.1.0. That version has no
`mujoco_playground.config`, and brax, flax and mujoco-mjx were missing.

Fix: `uv pip install --python .venv/bin/python "playground==0.0.5"`

Run scripts with the venv python directly or `uv run --no-sync`, so uv
does not reinstall the newest version.

## Problem 2: mujoco_menagerie download failed
The library's own `git clone` failed with status 128 and hides git's
error message. The cause is not identified.

Fix: clone https://github.com/deepmind/mujoco_menagerie.git manually,
check out commit 14ceccf557cc47240202f2354d684eca58ff8de4, and place it
in `.venv/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie`.

## Problem 3: brax 0.14.2 and a JAX that is too new
With JAX 0.12.1, training failed at startup with
`jax.device_put_replicated is deprecated`. That function was removed in
newer JAX, and brax 0.14.2 still calls it.

Fix: `uv pip install --python .venv/bin/python "jax[cuda12]<0.10"`
(this installed jax 0.9.2).

## Working versions
```
brax==0.14.2
jax==0.9.2
jaxlib==0.9.2
mujoco==4.0.1
mujoco-mjx==4.0.1
playground==0.0.5
```

## Verification
`scripts/check_env.py`: all imports OK, JAX sees the GPU (CudaDevice).
`scripts/train_small.py` completes a 1M-step run.
