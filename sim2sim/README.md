# Keyboard sim2sim: two-robot box carry

Two Unitree G1 robots carry a long box in MuJoCo. You drive the team with the keyboard: every
key queues one team skill unit (lift, put down, step forward / backward / left / right, turn), and both robots execute
it together. Each robot runs its own policy process (a frozen SONIC tracking model plus a residual policy shared by both
robots) and only sees its own observations.

Two hand models are included, both with the same contact settings (elliptic friction cone, `impratio` 5, torsional
friction on the hands and the box):

| Hands | Scene config |
|---|---|
| Rubber hands (default) | `config/scene/g1_29dof_rubberhand-dual-skillbox-box0-closer5-even-grip-box155.yaml` |
| Dex3 hands, fingers fixed as fists | `config/scene/g1_29dof_dex3closed-dual-skillbox-box0-closer5-even-grip-box155.yaml` |

## Install

Tested on Ubuntu with Python 3.12.

```bash
pip install -r requirements.txt
```

## Run

Open four terminals and run every command from this folder (`sim2sim/`).

1. Simulator (rubber hands; for Dex3 hands pass the Dex3 scene config from the table above)

```bash
python sim_env/hdmi.py --scene_config config/scene/g1_29dof_rubberhand-dual-skillbox-box0-closer5-even-grip-box155.yaml
```

2. Policy of robot 0

```bash
python rl_policy/box_transport.py --policy_config checkpoints/box_carry_policy/agent_0/policy_config.yaml
```

3. Policy of robot 1

```bash
python rl_policy/box_transport.py --policy_config checkpoints/box_carry_policy/agent_1/policy_config.yaml
```

4. Keyboard controller (type the keys in this terminal)

```bash
python scripts/multi_agent_controller.py
```

Then:

1. press `i` in the controller terminal (init pose),
2. click the simulator window and press `8` a few times to lower the robots on the gantry until their feet are on the
   ground,
3. press `]` in the controller terminal (start the policies and release the gantry), and drive the team.

## Keys

| Key | Action |
|---|---|
| `i` | init pose |
| `8` | lower the robots on the gantry (press in the simulator window) |
| `]` | start the policies and release the gantry |
| `r` | lift the box |
| `f` | put the box down |
| `w` / `s` | step forward / backward |
| `a` / `d` | step left / right |
| `q` / `e` | turn 15 deg clockwise / counter-clockwise |
| `c` | stop the policies and re-enable the gantry |

- Directions are in robot 0's view.
- Units run back to back. A key pressed while a unit is running is queued; pressing another key before the queued unit
  starts replaces it.
- Keys that do not fit the current state are ignored: moves and `f` need the box lifted, `r` needs it on the floor.

The simulator window shows the state of the team: the unit being executed and the queued one (top left), the last key
and whether it was accepted or ignored (top right), the key map (bottom left), and arrows above the robots (green: unit
being executed, yellow: queued unit, red flash: ignored key).

Example: `i`, `8` until the feet touch the ground, `]`, then `r`, `w`, `w`, `a`, `q`, `f`.

## Offline check

Checks the skill sequencer and runs both policies without the simulator:

```bash
python scripts/test_skill_sequencer.py
```

## Acknowledgements and licenses

- The simulation and deployment framework is adapted from the HDMI sim2real code,
  [EGalahad/sim2real](https://github.com/EGalahad/sim2real).
- `checkpoints/SONIC/` contains the released weights of NVIDIA GEAR SONIC
  ([NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)), unmodified.
  Licensed by NVIDIA Corporation under the NVIDIA Open Model License (see `checkpoints/SONIC/LICENSE`).
- The robot meshes in `data/robots/g1/meshes/` are derived from Unitree's G1 description (BSD-3-Clause, see
  `data/robots/g1/LICENSE_UNITREE`).
