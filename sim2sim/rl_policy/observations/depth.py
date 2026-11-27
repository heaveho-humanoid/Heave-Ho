from __future__ import annotations

import numpy as np

from .base import Observation


class warp_depth_camera(Observation):
    """
    Flattened depth in **meters**, clipped to ``[min_depth, far_clip]`` (near/far plane),
    from ``state_processor.latest_depth_m``. No linear normalization to ``[0, 1]``.

    Populated from shared memory (sim publisher or real capture thread).
    """

    def __init__(
        self,
        height: int,
        width: int,
        min_depth: float,
        far_clip: float,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.out_h = int(height)
        self.out_w = int(width)
        self.min_depth = float(min_depth)
        self.far_clip = float(far_clip)

    def compute(self) -> np.ndarray:
        d = self.state_processor.latest_depth_m
        if d is None or d.size == 0:
            d = np.full((self.out_h, self.out_w), self.far_clip, dtype=np.float32)

        depth = np.clip(d, self.min_depth, self.far_clip).astype(np.float32, copy=False)
        return np.expand_dims(depth, 0)