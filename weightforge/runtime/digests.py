"""Canonical parameter leaves and sorted model roots, shared by full and incremental checks."""

import hashlib
import json

import torch


def parameter_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    leaf = hashlib.sha256()
    leaf.update(json.dumps([str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
    leaf.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return leaf.hexdigest()


def model_leaves(module: torch.nn.Module) -> dict[str, str]:
    physical = {}
    leaves = {}
    for name, parameter in module.named_parameters(remove_duplicate=False):
        if id(parameter) not in physical:
            physical[id(parameter)] = parameter_digest(parameter)
        leaves[name] = physical[id(parameter)]
    return leaves


def combine_leaves(leaves: dict[str, str]) -> str:
    root = hashlib.sha256()
    for name in sorted(leaves):
        root.update(json.dumps(name).encode() + b"\0" + bytes.fromhex(leaves[name]))
    return root.hexdigest()


def logical_state_id(base: str, manifests: list[dict]) -> str:
    return hashlib.sha256(json.dumps([base, manifests], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
