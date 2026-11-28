import importlib
import os
from importlib.metadata import version

import mujoco_playground

pkg_dir = os.path.dirname(mujoco_playground.__file__)
print("mujoco_playground location:", pkg_dir)
print("contents:", sorted(os.listdir(pkg_dir)))
print()

for pkg in ["playground", "brax", "mujoco", "mujoco-mjx", "jax", "jaxlib"]:
    try:
        print(pkg, version(pkg))
    except Exception:
        print(pkg, "not found")
print()

for name in [
    "mujoco_playground.config",
    "mujoco_playground.config.locomotion_params",
    "playground.common.runner",
]:
    try:
        importlib.import_module(name)
        print("OK  ", name)
    except Exception as e:
        print("FAIL", name, "->", type(e).__name__, e)
