<p align="center"><img src="./assets/walk.gif" alt="The Pi Plus walks in simulation with a policy trained in this repository" width="640"></p>
<p align="center"><em>Policy of the run <code>walk_legmodel_v4</code> in simulation: it walks up to 1.0 m/s and turns.</em></p>

# pi_mjlab

pi_mjlab is an [mjlab](https://github.com/mujocolab/mjlab) integration for the HighTorque Pi Plus humanoid robot
(the Hamburg Bit-Bots robot for RoboCup soccer).
It provides the Pi Plus robot model, a leg actuator model, and an
[Adversarial Motion Priors](https://arxiv.org/abs/2104.02180) (AMP) training pipeline.
The pipeline trains a velocity-command walking policy that uses the style of reference motions.

<img src="./assets/pi_plus_default_pose.png" alt="The HighTorque Pi Plus in its default pose, seen from three sides">

## Origin

This repository started as a copy of
[booster_mjlab](https://github.com/IntelligentRoboticsLab/booster_mjlab) of the whIRLwind team
(an mjlab integration for the Booster K1). The AMP pipeline, the K1 tasks and the tracking tasks
come from that project. The Python package has a new name (`booster_mjlab` is now `pi_mjlab`).

What this repository adds for the Pi Plus:

- The robot model (`src/pi_mjlab/robots/piplus`) and the velocity task with AMP
  (`src/pi_mjlab/tasks/velocity/config/piplus`).
- Reference motions for the Pi Plus (see [Reference motions](#reference-motions)).
- A gait clock. The policy has one extra action that sets the clock frequency. The clock is part of the observation.
  The clock stops at a double support phase when the robot stands.
- A stand flag in the observation, and a reward for the default pose while the robot stands.
- Left/right symmetry: data augmentation and a mirror loss (the `-DA-` task).
- A model of the leg actuators from system identification: kp 50, kd 2.0, torque limit, a delay of 2 to 4 physics steps
  and randomization for each environment.
- Randomization of the IMU mounting, a minimum base height for termination, and extra rewards for the walking style
  (feet height, feet parallel to the heading, low-speed tracking).

The K1 tasks and the tracking tasks of the original project are still in this repository.
They were not changed (apart from the package name) or tested for the Pi Plus project.

## Getting started

Training needs an NVIDIA GPU. The code was run with Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:bit-bots/pi_mjlab.git && cd pi_mjlab
uv run list_envs
```

The last command makes the environment and prints all registered tasks. The Pi Plus tasks are:

| Task | Content |
|---|---|
| `Mjlab-Velocity-Flat-Amp-DA-HighTorque-PiPlus` | Velocity walking on flat ground, AMP, with symmetry augmentation and mirror loss. This is the task of the walk policy. |
| `Mjlab-Velocity-Flat-Amp-HighTorque-PiPlus` | The same task without the symmetry data augmentation. |

## Training and playing

```bash
uv run train Mjlab-Velocity-Flat-Amp-DA-HighTorque-PiPlus --env.scene.num-envs 4096 \
    --agent.logger tensorboard --agent.run-name my_walk_run
```

The logs go to `logs/rsl_rl/piplus_velocity_amp_symmetric/<date>_<run name>`.
A run of 30000 iterations with 4096 environments took about 13 hours on one RTX 5090 that other jobs also used.

Evaluate a checkpoint in the browser viewer:

```bash
uv run play Mjlab-Velocity-Flat-Amp-DA-HighTorque-PiPlus --checkpoint-file logs/rsl_rl/<experiment>/<run>/model_29999.pt \
    --num-envs 1 --viewer viser
```

Training and playing use the settings of the task. Change single values with command line options,
for example `--env.rewards.track-linear-velocity.weight 3.5`. Run `uv run train <task> --help` for all options.

## Reference motions

`data/motions` contains the reference motions for the AMP style reward.
The motions are in the repository (about 10 MB). The tasks read `data/motions/lafan_walk_run_v3_inplace`.
See [data/motions/README.md](data/motions/README.md) for the source, the clips and the license notes.

## Branches

- `main`: the settings of the walk policy `walk_legmodel_v4`. This is the policy that the Bit-Bots robot software
  used before the fast walk (gait clock of 1 to 2 Hz, forward commands up to 1.2 m/s).
- `fast-walk-wip`: work in progress for a faster walk. The gait clock can reach 3 Hz, the forward command range grows
  in steps up to 2.0 m/s during training, and the rewards for speed tracking and for the default pose at stand are
  stronger. The training starts with the settings of `main` and changes them at iteration 5000. The run
  `walk_legmodel_v7` used these settings.

## Deployment

The deployment code is in the Bit-Bots robot software
([bitbots_main](https://github.com/bit-bots/bitbots_main), package `bitbots_rl_motion`,
branch `feature/piplus-amp-walk-kick-policies`). Its documentation page "Pi Plus AMP Walk and Kick Policies"
shows the observation, the action, the joint order and the gait clock of the walk policy.

The training runner writes `policy.onnx` only with the Weights & Biases logger (`--agent.logger wandb`).
The ONNX model contains the observation normalization. The deployed node gives it the raw observation.

## Acknowledgements and license

The code is based on [booster_mjlab](https://github.com/IntelligentRoboticsLab/booster_mjlab) by the whIRLwind team,
built on [mjlab](https://github.com/mujocolab/mjlab). The reference motions come from the
[LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) dataset (see `data/motions/README.md`).
The original repository is under the Apache License 2.0. This repository uses the same license (see `LICENSE`).
The reference motions keep the license terms of their own sources (see `data/motions/README.md`).
