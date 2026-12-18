"""Portable actor-only archive shared by training export and league load."""

from dataclasses import asdict
import json

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.contest import contract_sample

from .features import encode, feature_metadata
from .model import NetworkConfig, create_actor


MODEL_VERSION = 1


def _metadata(config):
    return {"model_version": MODEL_VERSION, "features": feature_metadata(), "network": asdict(config)}


def save_actor(file, parameters, config):
    arrays = {f"parameter_{i}": np.asarray(value) for i, value in enumerate(jax.tree.leaves(parameters))}
    np.savez_compressed(file, metadata=json.dumps(_metadata(config), sort_keys=True), **arrays)


def load_actor(file):
    with np.load(file, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        config = NetworkConfig(**metadata["network"])
        if metadata != _metadata(config):
            raise ValueError("Actor archive does not match the runtime observation or model schema")
        sample = contract_sample()
        features = encode(sample.observations[0], sample.roster, sample.tactics[0])
        expected, treedef = jax.tree.flatten(create_actor(jax.random.key(0), features, config))
        names = [f"parameter_{i}" for i in range(len(expected))]
        if set(archive.files) != {*names, "metadata"}:
            raise ValueError("Actor archive parameter list is incomplete or incompatible")
        leaves = []
        for name, template in zip(names, expected, strict=True):
            data = archive[name]
            if data.shape != template.shape or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"Invalid actor array {name}")
            leaves.append(jnp.asarray(data))
    return jax.tree.unflatten(treedef, leaves), config
