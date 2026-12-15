# Reference environment

`requirements-lock.txt` pins the package versions the environment was developed and tested with. The package itself only needs `jax` and `numpy` (see `pyproject.toml`). Use the lock file to reproduce seeded results exactly.

| Item | Version |
|---|---|
| OS | Linux x86_64 (glibc 2.28 or later) |
| Python | CPython 3.12.14 |
| JAX | `jax` / `jaxlib` 0.11.2, `jax-cuda12-plugin` 0.11.2 (CUDA 12.9 wheels) |
| NumPy | 2.5.3 |
| GPUs used for testing | NVIDIA A10, RTX A6000, RTX 3090 |

You do not need a system CUDA toolkit. The CUDA runtime libraries come from the `nvidia-*-cu12` wheels, so only an NVIDIA driver that supports CUDA 12 is required.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"
```

For CPU-only use, set `JAX_PLATFORMS=cpu`. The GPU packages may stay installed.

## Reproducibility settings

Set these before starting Python (see the [README](README.md)):

```bash
export JAX_THREEFRY_PARTITIONABLE=0
export XLA_FLAGS="--xla_gpu_autotune_level=0"
```

On GPU, the same seed, configuration and batch layout give the same result in separate processes. Results can still differ across JAX versions, device types, device counts, batch shapes, and between scalar and batched execution. GPU memory preallocation (`XLA_PYTHON_CLIENT_PREALLOCATE`) can also change results, so keep it fixed for a series of comparisons.
