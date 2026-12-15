"""Transfer bounded NumPy frame trees through a shared memory file descriptor."""

from __future__ import annotations

import mmap
import os

import jax
import numpy as np


_FRAME_FIELDS = ("states", "actions", "policy_telemetry", "receipts", "valid")


def pack_shared_chunks(group, *, byte_limit: int, min_bytes: int = 0):
    """Return an owned fd, mapping, size, and small pipe metadata, or None."""
    rows = []
    arrays = []
    size = 0
    for index, frame_offset, chunk in group:
        frames = tuple(getattr(chunk, field) for field in _FRAME_FIELDS)
        leaves, structure = jax.tree.flatten(frames)
        specs = []
        for leaf in leaves:
            array = np.asarray(leaf)
            if array.dtype.hasobject:
                raise TypeError("shared frame arrays cannot have object dtype")
            size = (size + 7) & ~7
            specs.append((array.dtype.str, array.shape, size))
            arrays.append((array, size))
            size += array.nbytes
        header = chunk._replace(**dict.fromkeys(_FRAME_FIELDS))
        rows.append((index, frame_offset, header, structure, specs))
    if size < min_bytes or size > byte_limit:
        return None

    allocation = max(size, 1)
    fd = os.memfd_create("messi-report-chunks", flags=os.MFD_CLOEXEC)
    mapping = None
    try:
        os.ftruncate(fd, allocation)
        mapping = mmap.mmap(fd, allocation, access=mmap.ACCESS_WRITE)
        for array, offset in arrays:
            if array.nbytes:
                contiguous = np.ascontiguousarray(array)
                mapping[offset:offset + array.nbytes] = memoryview(contiguous).cast("B")
        return fd, mapping, allocation, rows
    except BaseException:
        if mapping is not None:
            mapping.close()
        os.close(fd)
        raise


def unpack_shared_chunks(fd, size, rows):
    """Map a received fd and rebuild frame arrays without copying their bytes."""
    try:
        mapping = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    try:
        group = []
        for index, frame_offset, header, structure, specs in rows:
            leaves = [
                np.ndarray(shape, dtype=np.dtype(dtype), buffer=mapping, offset=offset)
                for dtype, shape, offset in specs
            ]
            frames = jax.tree.unflatten(structure, leaves)
            chunk = header._replace(**dict(zip(_FRAME_FIELDS, frames, strict=True)))
            group.append((index, frame_offset, chunk))
        return mapping, group
    except BaseException:
        mapping.close()
        raise
