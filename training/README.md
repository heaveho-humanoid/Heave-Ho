# Heave-Ho training example: two-robot box carry

This folder trains the two-robot box-carry policy used in the [keyboard sim2sim demo](../sim2sim/): two Unitree G1
robots (Dex3 hands fixed as fists) lift, carry and put down a box together, following a reference built from team skill
units (lift, put down, step forward / backward / left / right, turn). The hand model used in training has little
effect and needs no separate training: the same policy runs with either rubber hands or Dex3 hands in the sim2sim
demo.

Each robot runs the same policy on its own observations. The policy is a frozen
[SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) tracking model, which proposes a base action from the
reference motion, plus a residual network trained with MAPPO in two stages:

1. **Teacher** (`algo=mappo_roa_train`): sees privileged simulator state (observation group `priv`).
2. **Student** (`algo=mappo_roa_finetune`): starts from the teacher checkpoint and only uses observations that are
   available on the real robot (`command`, `policy`, and the SONIC base action). This is the deployed policy.

The commands below train the policy end to end; the result can be played directly in the sim2sim demo.

## Installation

Tested with Python 3.11, Isaac Sim 5.0 and Isaac Lab v2.2.0 on Ubuntu.

```bash
conda create -n heaveho python=3.11 -y
conda activate heaveho

# Isaac Sim 5.0
pip install "isaacsim[all,extscache]==5.0.0" --extra-index-url https://pypi.nvidia.com

# Isaac Lab v2.2.0
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && git checkout v2.2.0 && ./isaaclab.sh -i none && cd ..

# this folder
pip install -r requirements.txt
pip install -e .
```

## Training

Run from this folder.

`total_frames` (`cfg/train.yaml`, 1e9 environment frames per stage) is deliberately large, because how long a stage
needs depends on the task and the settings. We recommend turning on Weights & Biases (see below), watching the reward
and episode-length curves, and stopping a stage early once they have converged. If you stop a stage early, use its
latest `checkpoint_<iter>.pt` instead of `checkpoint_final.pt` in the commands below.

**Teacher**

```bash
python scripts/train.py algo=mappo_roa_train task=G1/box_carry task.num_envs=4096 task.termination_mode=any headless=true algo.independent_networks=false algo.residual_base_key=sonic_base_action_ algo.student_with_residual=true algo.init_noise_scale=0.1 'algo.in_keys=[command,policy,priv]'
```

**Student** (pass the teacher's checkpoint)

```bash
python scripts/train.py algo=mappo_roa_finetune checkpoint_path=<teacher_dir>/checkpoint_final.pt task=G1/box_carry task.num_envs=4096 task.termination_mode=any headless=true algo.independent_networks=false algo.residual_base_key=sonic_base_action_ algo.student_with_residual=true 'algo.in_keys=[command,policy,priv]'
```

Checkpoints (`checkpoint_<iter>.pt` every 400 iterations, of which the newest 3 are kept, and `checkpoint_final.pt`) and
the resolved config are written
to the Hydra output folder `outputs/<date>/<time>-G1BoxCarry-ppo_roa/`.

Logging to [Weights & Biases](https://wandb.ai) is off by default. To turn it on, add
`wandb.mode=online wandb.entity=<your_entity>` (and optionally `wandb.project=<name>`); checkpoints are then also
uploaded to the run, and `checkpoint_path=run:<entity>/<project>/<run_id>` loads the final checkpoint of a run.

## From a trained policy to the sim2sim demo

After both stages, three steps take the student policy into the [keyboard sim2sim demo](../sim2sim/).

**1. Export** the student to ONNX (run from this folder):

```bash
python scripts/play.py checkpoint_path=<student_dir>/checkpoint_final.pt 'algo.in_keys=[command,policy,priv]' algo.residual_base_key=sonic_base_action_ algo.student_with_residual=true export_policy=true headless=true
```

This writes one ONNX policy and `policy_config.yaml` per robot to `scripts/exports/G1BoxCarry/<export>/agent_<k>/`
and prints the folder (`All 2 agent(s) exported to ...`). The script then keeps evaluating the policy; stop it with
`Ctrl+C`. Leave out `export_policy=true headless=true` to only watch the policy in Isaac Sim.

**2. Convert** the export into a sim2sim bundle:

```bash
python scripts/export_sim2sim_bundle.py --src scripts/exports/G1BoxCarry/<export> --dst ../sim2sim/checkpoints/my_policy
```

This points the reference to the sim2sim skill-unit library, sets the box of the sim2sim scene and adds the SONIC ONNX
files; the network itself is copied unchanged. The exported network takes the SONIC base action as an input, so the
deployment side runs SONIC as well, as the sim2sim demo does.

**3. Run** the sim2sim demo as described in the [sim2sim README](../sim2sim/README.md), with your bundle for the two
robot policies (run from `../sim2sim/`):

```bash
python rl_policy/box_transport.py --policy_config checkpoints/my_policy/agent_0/policy_config.yaml
```

```bash
python rl_policy/box_transport.py --policy_config checkpoints/my_policy/agent_1/policy_config.yaml
```

## Options

- `algo.independent_networks`: `false` (default) shares one network between the robots; `true` gives each robot
  its own networks (teacher and student). Use the same value in both stages. The critic is always one centralized MAPPO
  critic that sees the observations of both robots and outputs a value per robot.
- `task.num_envs`: number of simulated scenes (each holds two robots).

## What is in this folder

| Path | Content |
|---|---|
| `cfg/task/G1/box_carry.yaml` | complete task config: observations, rewards, randomization, terminations |
| `cfg/train.yaml`, `cfg/play.yaml` | run settings for training and playing |
| `active_adaptation/learning/ppo/ppo_roa.py` | MAPPO teacher / student with the residual policy |
| `active_adaptation/envs/` | the Isaac Lab environment and its MDP terms |
| `active_adaptation/utils/sonic_base.py` | SONIC (PyTorch) used as the base policy during training |
| `data/motion/g1/box_carry_train/` | reference motion: one long chain of random skill units per box, for three box sizes |
| `active_adaptation/assets/` | G1 with fixed Dex3 hands (URDF + meshes), the box, the SONIC weights |

## Acknowledgements and licenses

- The training framework is adapted from [HDMI](https://github.com/LeCAR-Lab/HDMI). Files that carry an MIT license
  header (Botian Xu) keep it.
- `active_adaptation/assets/sonic/sonic_release_g1_dyn.pt` holds the released weights of NVIDIA GEAR SONIC
  ([NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)).
  Licensed by NVIDIA Corporation under the NVIDIA Open Model License (see `active_adaptation/assets/sonic/LICENSE`).
- The G1 model in `active_adaptation/assets/g1/` is derived from Unitree's G1 description (BSD-3-Clause, see
  `active_adaptation/assets/g1/LICENSE_UNITREE`).
