"""Canonical parameter leaves and sorted model roots, shared by full and incremental checks."""

import hashlib
import json

import torch


def parameter_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    leaf = hashlib.sha256()
    q_packed = getattr(tensor, "_wf_q_packed", None)
    q_scales = getattr(tensor, "_wf_q_scales", None)
    q_bits = getattr(tensor, "_wf_q_bits", None)
    if isinstance(q_packed, torch.Tensor) and isinstance(q_scales, torch.Tensor):
        packed_cpu = q_packed.detach().cpu().contiguous()
        scales_cpu = q_scales.detach().cpu().contiguous()
        leaf.update(
            json.dumps(
                [
                    f"quantized_{q_bits}bit",
                    list(value.shape),
                    str(packed_cpu.dtype),
                    list(packed_cpu.shape),
                    str(scales_cpu.dtype),
                    list(scales_cpu.shape),
                ],
                separators=(",", ":"),
            ).encode()
        )
        leaf.update(packed_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        leaf.update(scales_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        return leaf.hexdigest()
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
