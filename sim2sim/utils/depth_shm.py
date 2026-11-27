"""
Cross-process depth frame in shared memory (float32 meters, HxW).

Seqlock header (32 bytes) + float32 payload. One writer (sim thread/worker or camera
thread); policy process only reads — same layout for sim and real.
"""

from __future__ import annotations

import os
import struct
from multiprocessing import shared_memory
from typing import Optional, Tuple

import numpy as np

DEPTH_SHM_MAGIC = int.from_bytes(b"DPTHDEPT", "little")


def _posix_shm_stop_exit_unlink(shm: shared_memory.SharedMemory) -> None:
    """
    On POSIX, ``multiprocessing.shared_memory.SharedMemory`` registers every open
    (including attach-only ``create=False``) with ``resource_tracker``. When this
    process exits, the tracker calls ``shm_unlink`` on registered names, which removes
    the name from ``/dev/shm`` while the writer may still be running — later
    ``shm_open`` then fails with ENOENT. Attachers must unregister so only the
    creator's exit cleanup applies to the segment name.
    """
    if os.name != "posix":
        return
    from multiprocessing import resource_tracker

    resource_tracker.unregister(shm._name, "shared_memory")

_HEADER = struct.Struct("<QQIIII")  # magic, seq, h, w, tick, _pad — 32 bytes
HEADER_SIZE = _HEADER.size
_PAYLOAD_OFFSET = HEADER_SIZE


class DepthShmBuffer:
    """Single writer, multiple readers; readers use seqlock retry."""

    def __init__(
        self,
        name: str,
        max_height: int,
        max_width: int,
        *,
        create: bool,
    ):
        self.name = name
        self.max_h = int(max_height)
        self.max_w = int(max_width)
        self.payload_bytes = self.max_h * self.max_w * 4
        self.size = HEADER_SIZE + self.payload_bytes

        if create:
            if max_height <= 0 or max_width <= 0:
                raise ValueError("max_height and max_width must be positive when create=True")
            try:
                self.shm = shared_memory.SharedMemory(name=name, create=True, size=self.size)
            except FileExistsError:
                self.shm = shared_memory.SharedMemory(name=name, create=False)
                _posix_shm_stop_exit_unlink(self.shm)
                if self.shm.size != self.size:
                    self.shm.close()
                    raise ValueError(
                        f"Existing shm {name!r} has size {self.shm.size}, need {self.size}"
                    ) from None
        else:
            self.shm = shared_memory.SharedMemory(name=name, create=False)
            _posix_shm_stop_exit_unlink(self.shm)

        self.payload_bytes = len(self.shm.buf) - HEADER_SIZE
        if self.payload_bytes < 4:
            self.shm.close()
            raise ValueError(f"Shared memory {name!r} too small")

        if not create:
            magic = _HEADER.unpack_from(self.shm.buf, 0)[0]
            if magic != DEPTH_SHM_MAGIC:
                self.shm.close()
                raise ValueError(
                    f"Shared memory {name!r} magic mismatch (not a sim2real depth buffer)"
                )

        if create:
            _HEADER.pack_into(self.shm.buf, 0, DEPTH_SHM_MAGIC, 0, 0, 0, 0, 0)

    def close(self, *, unlink: bool = False) -> None:
        if getattr(self, "shm", None) is None:
            return
        name = self.name
        self.shm.close()
        del self.shm  # type: ignore[misc]
        if unlink:
            try:
                # Python 3.12: unlink is an instance method, not __init__ arg.
                shm = shared_memory.SharedMemory(name=name, create=False)
                try:
                    shm.unlink()
                finally:
                    shm.close()
            except FileNotFoundError:
                pass

    def write(self, depth_m: np.ndarray, tick: int = 0) -> None:
        """Writer only. depth_m shape (H,W) float32 meters."""
        d = np.asarray(depth_m, dtype=np.float32)
        if d.ndim != 2:
            raise ValueError("depth_m must be 2D")
        h, w = int(d.shape[0]), int(d.shape[1])
        if h > self.max_h or w > self.max_w:
            raise ValueError(f"depth ({h},{w}) exceeds max ({self.max_h},{self.max_w})")
        n = h * w
        if n * 4 > self.payload_bytes:
            raise ValueError("depth larger than shared memory payload")

        buf = self.shm.buf
        _, seq, _, _, _, _ = _HEADER.unpack_from(buf, 0)
        seq += 1
        _HEADER.pack_into(buf, 0, DEPTH_SHM_MAGIC, seq, h, w, int(tick) & 0xFFFFFFFF, 0)

        dst = np.ndarray(
            (n,),
            dtype=np.float32,
            buffer=memoryview(buf)[_PAYLOAD_OFFSET : _PAYLOAD_OFFSET + n * 4],
        )
        dst[:] = d.ravel()
        seq += 1
        _HEADER.pack_into(
            buf, 0, DEPTH_SHM_MAGIC, seq, h, w, int(tick) & 0xFFFFFFFF, 0
        )

    def read_latest_copy(self) -> Optional[Tuple[np.ndarray, int]]:
        """Return (depth_HxW float32 meters, tick) or None if torn / empty."""
        buf = self.shm.buf
        for _ in range(64):
            magic, s1, h, w, tick, _ = _HEADER.unpack_from(buf, 0)
            if magic != DEPTH_SHM_MAGIC or s1 & 1:
                continue
            if h <= 0 or w <= 0:
                return None
            n = h * w
            if n * 4 > self.payload_bytes:
                return None
            end = _PAYLOAD_OFFSET + n * 4
            if end > len(buf):
                return None
            arr = np.ndarray(
                (h, w),
                dtype=np.float32,
                buffer=memoryview(buf)[_PAYLOAD_OFFSET:end],
            ).copy()
            magic2, s2, h2, w2, tick2, _ = _HEADER.unpack_from(buf, 0)
            if magic2 == DEPTH_SHM_MAGIC and s1 == s2 and h == h2 and w == w2:
                return arr, int(tick2)
        return None
