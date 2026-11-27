"""
Simulation depth -> shared memory (async worker only).

The OpenGL/EGL context behind MuJoCo's renderer must be created and used on the *same*
thread. ``GymnasiumMujocoRendererDepth`` is therefore constructed only on a dedicated
worker thread. The sim thread calls ``publish`` with ``mj_data``; it copies ``qpos`` and
signals the worker, which runs ``mj_forward`` and renders depth into shared memory.
"""

from __future__ import annotations

import threading
from queue import Empty, Full, Queue

import mujoco
import numpy as np
from loguru import logger

from utils.depth_shm import DepthShmBuffer

from sim_env.utils.depth_renderer import GymnasiumMujocoRendererDepth, make_depth_renderer


class SimDepthShmPublisher:
    """Depth rendering runs on a background thread; ``publish`` is non-blocking."""

    def __init__(
        self,
        model: mujoco.MjModel,
        robot_config: dict,
        shm: DepthShmBuffer,
    ):
        self._model = model
        self._robot_config = robot_config
        self._shm = shm
        self._nq = model.nq
        self._q_a = np.zeros(self._nq, dtype=np.float64)
        self._q_b = np.zeros(self._nq, dtype=np.float64)
        self._buf_idx = 0
        self._q_queue: Queue[tuple[int, int]] = Queue(maxsize=1)
        self._stop = threading.Event()
        self._qsnap = np.zeros(self._nq, dtype=np.float64)

        self._renderer: GymnasiumMujocoRendererDepth | None = None

        self._mjd_w = mujoco.MjData(model)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        logger.info("Depth SHM: worker started (GymnasiumMujocoRendererDepth on worker)")

    def _make_renderer(self) -> GymnasiumMujocoRendererDepth:
        return make_depth_renderer(self._model, self._robot_config)

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=2.0)
        self._worker = None  # type: ignore[assignment]
        r = self._renderer
        self._renderer = None
        if r is not None:
            try:
                r.close()
            except Exception as exc:
                logger.debug("Depth renderer close: {}", exc)

    def publish(self, mj_data: mujoco.MjData) -> None:
        tick = int(mj_data.time * 1000)
        bi = self._buf_idx & 1
        tgt = self._q_a if bi == 0 else self._q_b
        np.copyto(tgt, mj_data.qpos)
        self._buf_idx += 1

        try:
            while True:
                self._q_queue.get_nowait()
        except Empty:
            pass
        try:
            self._q_queue.put_nowait((bi, tick))
        except Full:
            try:
                self._q_queue.get_nowait()
            except Empty:
                pass
            try:
                self._q_queue.put_nowait((bi, tick))
            except Full:
                pass

    def _worker_loop(self) -> None:
        renderer: GymnasiumMujocoRendererDepth | None = None
        while not self._stop.is_set():
            try:
                bi, tick = self._q_queue.get(timeout=0.25)
            except Empty:
                continue
            try:
                if renderer is None:
                    renderer = self._make_renderer()
                    self._renderer = renderer
                    logger.info(
                        "Depth SHM: GymnasiumMujocoRendererDepth (camera={!r}) created on worker thread",
                        self._robot_config.get("DEPTH_CAMERA_NAME"),
                    )
                assert renderer is not None
                src = self._q_a if bi == 0 else self._q_b
                np.copyto(self._qsnap, src)
                self._mjd_w.qpos[:] = self._qsnap
                mujoco.mj_forward(self._model, self._mjd_w)
                depth = renderer.render_meters(self._mjd_w)
                self._shm.write(depth, tick=tick)
            except Exception as exc:
                logger.warning("Depth SHM worker failed: {}", exc)
