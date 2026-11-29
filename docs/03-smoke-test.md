# Stage 2: first training run (smoke test)

## Setup
- scripts/train_small.py reuses the upstream runner with smaller PPO
  settings: 1024 envs, batch size 128, 8 minibatches, 1M timesteps,
  3 evaluations
- Task: flat_terrain, imitation reward on (default in joystick.py)
- Observation size 101, 14 actions (legs and head)

## Results
| Step | Eval reward |
|---|---|
| 0 | 12.5 |
| 512,000 | 21.2 |
| 1,024,000 | 35.2 |

About 100 s between evaluations. This is a very short run (the upstream
default is 150M steps), so these numbers only show the pipeline works.

## Playback
The exported ONNX policy ran in MuJoCo (mujoco_infer.py): the duck
stands and wiggles. The viewer crashed when launched from VS Code's
terminal (GLib settings error) and worked from a normal terminal.

![smoke test](../results/smoke_test_1M_standing.png)
