"""Symmetric per-row 8-bit and 4-bit parameter quantization, dequantization, and packed representation hashing (Slice 7.2)."""

from typing import Literal

import torch


def quantize_tensor_representation(
    tensor: torch.Tensor,
    bits: Literal["8bit", "4bit"],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a tensor into (packed_weights, fp32_scales, dequantized_tensor)."""
    orig_shape = tensor.shape
    orig_dtype = tensor.dtype
    orig_device = tensor.device
    f_cpu = tensor.detach().float().cpu().contiguous()

    if f_cpu.ndim >= 2:
        mat = f_cpu.reshape(f_cpu.shape[0], -1)
    else:
        mat = f_cpu.reshape(1, -1)

    max_abs = mat.abs().amax(dim=-1, keepdim=True)
    qmax = 127.0 if bits == "8bit" else 7.0
    scales = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs)).to(torch.float32)
    q_int = torch.clamp(torch.round(mat / scales), -qmax, qmax).to(torch.int8)

    if bits == "8bit":
        packed = q_int.contiguous()
        deq_mat = q_int.to(torch.float32) * scales
    else:
        # Pack pairs of signed 4-bit integers (shifted by +8 into [1..15]) into uint8 bytes
        shifted = (q_int.to(torch.int16) + 8).to(torch.uint8)
        cols = shifted.shape[1]
        if cols % 2 == 1:
            shifted = torch.cat([shifted, torch.full((shifted.shape[0], 1), 8, dtype=torch.uint8)], dim=1)
        even = shifted[:, 0::2]
        odd = shifted[:, 1::2]
        packed = ((even << 4) | (odd & 0x0F)).contiguous()
        deq_mat = q_int.to(torch.float32) * scales

    dequantized = deq_mat.reshape(orig_shape).to(device=orig_device, dtype=orig_dtype)
    return packed, scales.contiguous(), dequantized


def dequantize_packed_representation(
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: Literal["8bit", "4bit"],
    target_shape: list[int] | tuple[int, ...],
    target_dtype: torch.dtype,
    target_device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Reconstruct the dequantized tensor from packed weights and scales."""
    packed_cpu = packed.detach().cpu().contiguous()
    scales_cpu = scales.detach().cpu().contiguous().to(torch.float32)
    if bits == "8bit":
        q_int = packed_cpu.to(torch.int8)
    else:
        high = (packed_cpu >> 4) & 0x0F
        low = packed_cpu & 0x0F
        interleaved = torch.stack([high, low], dim=-1).reshape(packed_cpu.shape[0], -1)
        total_cols = 1
        for d in target_shape[1:] if len(target_shape) >= 2 else target_shape:
            total_cols *= int(d)
        trimmed = interleaved[:, :total_cols]
        q_int = (trimmed.to(torch.int16) - 8).to(torch.int8)
    deq = (q_int.to(torch.float32) * scales_cpu).reshape(target_shape)
    return deq.to(device=target_device, dtype=target_dtype)


def attach_quantized_metadata(
    param: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: Literal["8bit", "4bit"],
) -> None:
    param._wf_q_packed = packed.detach().cpu().contiguous().clone()
    param._wf_q_scales = scales.detach().cpu().contiguous().clone()
    param._wf_q_bits = bits
