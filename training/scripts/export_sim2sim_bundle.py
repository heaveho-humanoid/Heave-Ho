"""Turn a policy exported by `scripts/play.py export_policy=true` into a bundle for the keyboard sim2sim demo (../sim2sim).

The exported policy_config.yaml describes the training setup; the sim2sim demo needs a few deployment settings on top:
  - every motion_path points to the sim2sim skill-unit library instead of the training reference
  - box_spec gets the size and mass of the box in the sim2sim scene
  - sonic_base_action gets the SONIC ONNX files and its deployment options
The policy network itself (policy.onnx) is copied unchanged.

    python scripts/export_sim2sim_bundle.py --src scripts/exports/G1BoxCarry/<export> --dst ../sim2sim/checkpoints/my_policy

then run the sim2sim demo with --policy_config ../sim2sim/checkpoints/my_policy/agent_<k>/policy_config.yaml.
"""
import argparse
import os
import shutil

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="export folder holding agent_0/, agent_1/")
    ap.add_argument("--dst", required=True, help="output bundle folder")
    ap.add_argument("--motion_root", default="data/motion/g1/skill_library/box1_155",
                    help="skill-unit library inside the sim2sim folder (holds agent_0/, agent_1/)")
    ap.add_argument("--box_size", type=float, nargs=3, default=[0.7, 0.155, 0.43], help="box size x y z (m) in the sim2sim scene")
    ap.add_argument("--box_mass", type=float, default=1.0, help="box mass (kg) in the sim2sim scene")
    ap.add_argument("--encoder", default="checkpoints/SONIC/model_encoder.onnx", help="SONIC encoder inside the sim2sim folder")
    ap.add_argument("--decoder", default="checkpoints/SONIC/model_decoder.onnx", help="SONIC decoder inside the sim2sim folder")
    a = ap.parse_args()

    agents = sorted(d for d in os.listdir(a.src) if d.startswith("agent_"))
    assert agents, f"no agent_* folders in {a.src}"
    for ag in agents:
        src, dst = os.path.join(a.src, ag), os.path.join(a.dst, ag)
        os.makedirs(dst, exist_ok=True)
        for f in ("policy.onnx", "policy.json"):
            shutil.copy(os.path.join(src, f), dst)
        cfg = yaml.safe_load(open(os.path.join(src, "policy_config.yaml")))
        obs = cfg["observation"]
        assert "sonic_base_action_" in obs, f"{src}: not a SONIC + residual policy"

        motion_path = os.path.join(a.motion_root, ag)
        cfg["motion_path"] = motion_path
        for terms in obs.values():
            for term in (terms or {}).values():
                if isinstance(term, dict) and "motion_path" in term:
                    term["motion_path"] = motion_path
            if isinstance(terms, dict) and "box_spec" in terms:
                terms["box_spec"]["box_size"] = list(a.box_size)
                terms["box_spec"]["box_mass"] = a.box_mass
        obs["sonic_base_action_"]["sonic_base_action"] = {
            "motion_path": motion_path, "encoder_path": a.encoder, "decoder_path": a.decoder,
            "output": "hdmi", "last_action_mode": "commanded", "hold_last_frame": False, "heading_reinit": True,
        }
        with open(os.path.join(dst, "policy_config.yaml"), "w") as f:
            yaml.dump(cfg, f, sort_keys=False)
        print(f"{dst}: motion_path={motion_path}, box_spec={a.box_size} {a.box_mass} kg")


if __name__ == "__main__":
    main()
