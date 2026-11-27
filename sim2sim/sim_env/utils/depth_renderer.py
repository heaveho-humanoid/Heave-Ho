"""Gymnasium-based MuJoCo depth renderer (meters)."""

from __future__ import annotations

import mujoco
import numpy as np
from loguru import logger


def _normalized_depth_buffer_to_meters(
    depth_01: np.ndarray, model: mujoco.MjModel
) -> np.ndarray:
    """Convert Gymnasium depth buffer (0..1) to metric depth in meters."""
    z = np.asarray(depth_01, dtype=np.float64)
    extent = float(model.stat.extent)
    near = float(model.vis.map.znear) * extent
    far = float(model.vis.map.zfar) * extent
    denom = 1.0 - z * (1.0 - near / far)
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    return (near / denom).astype(np.float32)


def _parse_camera_name(robot_config: dict) -> str | None:
    raw = robot_config.get("DEPTH_CAMERA_NAME")
    if raw is None:
        return None
    name = str(raw).strip()
    if not name or name.lower() in ("null", "none"):
        return None
    return name


class GymnasiumMujocoRendererDepth:
    """
    Gymnasium ``MujocoRenderer`` depth pipeline:
    ``render("depth_array")`` + z-buffer to meters.

    Supports only named MJCF camera (``DEPTH_CAMERA_NAME``).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int,
        height: int,
        *,
        camera_name: str,
    ):
        try:
            from gymnasium.envs.mujoco.mujoco_rendering import (  # type: ignore[import-untyped]
                MujocoRenderer,
            )
        except ImportError as e:
            raise ImportError(
                "DEPTH_RENDERER_BACKEND=gymnasium requires gymnasium "
                "(and its deps, e.g. imageio)."
            ) from e

        self._MujocoRenderer = MujocoRenderer
        self._model = model
        self._width = int(width)
        self._height = int(height)
        self._camera_name = camera_name
        self._renderer = None

    def _depth_2_meters(self, depth: np.ndarray) -> np.ndarray:
        return _normalized_depth_buffer_to_meters(depth, self._model)

    def _ensure_renderer(self, data: mujoco.MjData) -> None:
        if self._renderer is not None:
            return
        kwargs: dict = dict(
            model=self._model,
            data=data,
            width=self._width,
            height=self._height,
            max_geom=8192,
            camera_name=self._camera_name,
        )
        self._renderer = self._MujocoRenderer(**kwargs)
        logger.info(
            "Gymnasium MujocoRenderer depth {}x{} (camera_name={!r})",
            self._width,
            self._height,
            self._camera_name,
        )

    def render_meters(self, data: mujoco.MjData) -> np.ndarray:
        self._ensure_renderer(data)
        assert self._renderer is not None
        frame = self._renderer.render("depth_array")
        if frame is None or np.asarray(frame).size == 0:
            logger.warning("MujocoRenderer depth_array returned empty")
            return np.zeros((self._height, self._width), dtype=np.float32)
        return self._depth_2_meters(np.asarray(frame, dtype=np.float32))

    def close(self) -> None:
        r = self._renderer
        self._renderer = None
        if r is not None:
            try:
                r.close()
            except Exception as exc:
                logger.debug("MujocoRenderer.close: {}", exc)


def make_depth_renderer(
    model: mujoco.MjModel,
    robot_config: dict,
) -> GymnasiumMujocoRendererDepth:
    """Factory kept for compatibility; always returns Gymnasium renderer."""
    rc = robot_config
    dw = int(rc.get("DEPTH_WIDTH", 106))
    dh = int(rc.get("DEPTH_HEIGHT", 60))
    camera_name = _parse_camera_name(rc)
    if camera_name is None:
        raise ValueError(
            "DEPTH_CAMERA_NAME is required for GymnasiumMujocoRendererDepth"
        )
    return GymnasiumMujocoRendererDepth(
        model,
        width=dw,
        height=dh,
        camera_name=camera_name,
    )
