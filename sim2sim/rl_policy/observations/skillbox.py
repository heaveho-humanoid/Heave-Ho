"""Observation terms of the HDMI skill-library box task (SONIC_res_SkillBox_*), command group.

  box_spec                  : nominal box [x, y, z, mass] (constant; set in the bundle's policy_config.yaml)
  ref_object_contact_future : the reference grasp label (motion.npz `object_contact`, [T, 2] left/right) at the
                              command future steps, flattened future-major [f0_l, f0_r, f1_l, ...] like HDMI's
                              `ref_object_contact_future_list[i].view(N, -1)`; indices clamp at the last frame.
"""
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .base import Observation
from .motion import _motion_obs


class box_spec(Observation):
    def __init__(self, box_size: List[float] = None, box_mass: float = None, **kwargs):
        super().__init__(**kwargs)
        assert box_size is not None and box_mass is not None, "box_spec needs box_size and box_mass in policy_config.yaml"
        assert len(box_size) == 3
        self.value = np.array(list(box_size) + [box_mass], dtype=np.float32)

    def compute(self) -> np.ndarray:
        return self.value


class ref_object_contact_future(_motion_obs):
    def __init__(self, motion_path: str, **kwargs):
        super().__init__(motion_path=motion_path, **kwargs)
        self.seq_view = self.motion_dataset if hasattr(self.motion_dataset, "contact_slice") else None
        if self.seq_view is not None: return                  # skill library: contact comes from the sequencer
        npz = sorted(Path(motion_path).rglob("*.npz"))
        assert len(npz) == 1, f"expected one motion.npz under {motion_path}, found {len(npz)}"
        contact = np.load(npz[0])["object_contact"]
        assert contact.ndim == 2 and contact.shape[0] == self.motion_length, (contact.shape, self.motion_length)
        self.contact = contact.astype(np.float32)

    def update(self, data: Dict[str, Any]) -> None:
        super().update(data)

    def compute(self) -> np.ndarray:
        if self.seq_view is not None:
            return self.seq_view.contact_slice(self.t[0], self.future_steps).reshape(-1)
        idx = np.clip(self.t[0] + self.future_steps, None, self.motion_length - 1)
        return self.contact[idx].reshape(-1)
