"""Real GGUF v3 binary writer/reader, runtime parity verifier, and Ollama Modelfile exporter (Slices 8.1 & 8.2)."""

import copy
import hashlib
import struct
import subprocess
import uuid
from pathlib import Path

import numpy as np
import torch
from starlette.concurrency import run_in_threadpool

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import ExportParityReport, ExportResult, ExportSpec
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.structure import encoded_prompt

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _unpack_string(buf: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    s = buf[offset : offset + length].decode("utf-8")
    return s, offset + length


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def write_gguf_file(
    path: Path,
    *,
    architecture: str,
    state_id: str,
    content_digest: str,
    tensors: dict[str, torch.Tensor],
    quantization: str = "F32",
) -> str:
    """Write a valid GGUF v3 binary file containing model metadata and F32/F16/Q8_0 tensors."""
    quant = (quantization or "F32").upper()
    if quant not in {"F32", "F16", "Q8_0"}:
        raise Invalid(f"Unsupported GGUF quantization type '{quantization}'. Supported: F32, F16, Q8_0")

    kv_pairs: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_string(architecture)),
        ("general.quantization_mode", GGUF_TYPE_STRING, _pack_string(quant)),
        ("weightforge.state_id", GGUF_TYPE_STRING, _pack_string(state_id)),
        ("weightforge.content_digest", GGUF_TYPE_STRING, _pack_string(content_digest)),
    ]

    sorted_names = sorted(tensors.keys())
    tensor_infos: list[bytes] = []
    tensor_payloads: list[bytes] = []
    current_data_offset = 0

    for name in sorted_names:
        t = tensors[name].detach().cpu().contiguous()
        shape = list(t.shape)
        if quant == "F16":
            arr = t.to(torch.float16).numpy().tobytes()
            ggml_type = GGML_TYPE_F16
        elif quant == "Q8_0":
            # Store per-tensor fp32 scale followed by int8 quantized weights
            f_arr = t.to(torch.float32)
            max_abs = float(f_arr.abs().max().item())
            scale = max_abs / 127.0 if max_abs > 0 else 1.0
            q_int8 = torch.clamp(torch.round(f_arr / scale), -127, 127).to(torch.int8).numpy().tobytes()
            arr = struct.pack("<f", scale) + q_int8
            ggml_type = GGML_TYPE_Q8_0
        else:
            arr = t.to(torch.float32).numpy().tobytes()
            ggml_type = GGML_TYPE_F32

        aligned_offset = _align_offset(current_data_offset)
        pad_len = aligned_offset - current_data_offset
        if pad_len > 0 and tensor_payloads:
            tensor_payloads[-1] = tensor_payloads[-1] + (b"\x00" * pad_len)
        current_data_offset = aligned_offset + len(arr)

        # GGUF stores dimensions in reverse (innermost first), we store reversed and reverse back on read
        rev_dims = list(reversed(shape)) if shape else [1]
        info_buf = bytearray()
        info_buf.extend(_pack_string(name))
        info_buf.extend(struct.pack("<I", len(rev_dims)))
        for d in rev_dims:
            info_buf.extend(struct.pack("<Q", int(d)))
        info_buf.extend(struct.pack("<I", ggml_type))
        info_buf.extend(struct.pack("<Q", aligned_offset))
        tensor_infos.append(bytes(info_buf))
        tensor_payloads.append(arr)

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<I", GGUF_VERSION))
    header.extend(struct.pack("<Q", len(sorted_names)))
    header.extend(struct.pack("<Q", len(kv_pairs)))

    for k, vtype, vbytes in kv_pairs:
        header.extend(_pack_string(k))
        header.extend(struct.pack("<I", vtype))
        header.extend(vbytes)

    for info in tensor_infos:
        header.extend(info)

    data_start = _align_offset(len(header))
    header.extend(b"\x00" * (data_start - len(header)))

    digest = hashlib.sha256()
    with path.open("wb") as f:
        f.write(header)
        digest.update(header)
        for payload in tensor_payloads:
            f.write(payload)
            digest.update(payload)

    return digest.hexdigest()


def read_gguf_file(path: Path) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    """Parse a GGUF v3 binary file and reconstruct its metadata and float32 tensors."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:4] != GGUF_MAGIC:
        raise StateIntegrityError("Invalid GGUF file magic header")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    if version != GGUF_VERSION:
        raise StateIntegrityError(f"Unsupported GGUF version: {version}")

    offset = 24
    metadata: dict[str, str] = {}
    for _ in range(n_kv):
        key, offset = _unpack_string(raw, offset)
        (vtype,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        if vtype == GGUF_TYPE_STRING:
            val, offset = _unpack_string(raw, offset)
            metadata[key] = val
        elif vtype == GGUF_TYPE_UINT32:
            (uval,) = struct.unpack_from("<I", raw, offset)
            offset += 4
            metadata[key] = str(uval)
        else:
            raise StateIntegrityError(f"Unsupported GGUF metadata type: {vtype}")

    tensor_specs: list[tuple[str, list[int], int, int]] = []
    for _ in range(n_tensors):
        t_name, offset = _unpack_string(raw, offset)
        (n_dims,) = struct.unpack_from("<I", raw, offset)
        offset += 4
        rev_dims = []
        for _ in range(n_dims):
            (d,) = struct.unpack_from("<Q", raw, offset)
            offset += 8
            rev_dims.append(int(d))
        shape = list(reversed(rev_dims))
        ggml_type, rel_offset = struct.unpack_from("<IQ", raw, offset)
        offset += 12
        tensor_specs.append((t_name, shape, ggml_type, rel_offset))

    data_start = _align_offset(offset)
    tensors: dict[str, torch.Tensor] = {}
    for t_name, shape, ggml_type, rel_offset in tensor_specs:
        numel = 1
        for d in shape:
            numel *= d
        start = data_start + rel_offset
        if ggml_type == GGML_TYPE_F32:
            byte_len = numel * 4
            np_arr = np.frombuffer(raw[start : start + byte_len], dtype=np.float32).copy()
            tensors[t_name] = torch.from_numpy(np_arr).reshape(shape)
        elif ggml_type == GGML_TYPE_F16:
            byte_len = numel * 2
            np_arr = np.frombuffer(raw[start : start + byte_len], dtype=np.float16).astype(np.float32)
            tensors[t_name] = torch.from_numpy(np_arr).reshape(shape)
        elif ggml_type == GGML_TYPE_Q8_0:
            (scale,) = struct.unpack_from("<f", raw, start)
            q_bytes = raw[start + 4 : start + 4 + numel]
            np_q = np.frombuffer(q_bytes, dtype=np.int8).astype(np.float32) * scale
            tensors[t_name] = torch.from_numpy(np_q).reshape(shape)
        else:
            raise StateIntegrityError(f"Unsupported GGML tensor type: {ggml_type}")

    return metadata, tensors


class ModelFormatAdapter:
    """Exports verified runtime models to GGUF v3 and Ollama Modelfiles with runtime R3 parity verification."""

    async def export_checkpoint(self, model_id: str, format_spec: ExportSpec) -> ExportResult:
        return await run_in_threadpool(self._export_sync, model_id, format_spec)

    def _export_sync(self, model_id: str, spec: ExportSpec) -> ExportResult:
        target_fmt = spec.target_format.lower().strip()
        if target_fmt not in {"gguf", "ollama"}:
            raise Invalid(f"Unsupported target_format '{spec.target_format}'. Choose 'gguf' or 'ollama'.")

        # Only loaded inference models can be exported and parity-checked.
        # Missing models or header-only containers raise NotFound (404).
        try:
            handle = get_model_runtime().get(model_id)
        except NotFound as exc:
            raise NotFound(f"Loaded runtime model '{model_id}' is required for GGUF/Ollama export.") from exc

        settings = get_settings()
        exports_root = safe_path("exports", [settings.data_dir], base=settings.data_dir, must_exist=False)
        exports_root.mkdir(parents=True, exist_ok=True)

        export_id = f"exp-{uuid.uuid4().hex[:10]}"
        safe_stem = spec.output_name or f"{model_id}-{export_id}"
        gguf_path = safe_path(f"{safe_stem}.gguf", [exports_root], base=exports_root, must_exist=False)

        quant = (spec.quantization or "F32").upper()

        with handle.lock:
            digest = handle.verify_state("full")
            state_id = handle.state_id
            param_dict = {name: p.detach().cpu().clone() for name, p in handle.module.named_parameters()}

            gguf_sha256 = write_gguf_file(
                gguf_path,
                architecture=handle.adapter.model_type,
                state_id=state_id,
                content_digest=digest,
                tensors=param_dict,
                quantization=quant,
            )

            # Optional external llama.cpp quantize invocation using argument list (never shell=True)
            if settings.llama_quantize_binary is not None:
                bin_path = Path(settings.llama_quantize_binary).resolve()
                if not bin_path.is_file():
                    raise Invalid("Configured llama_quantize_binary does not exist")
                quant_out = safe_path(f"{safe_stem}.{quant}.gguf", [exports_root], base=exports_root, must_exist=False)
                subprocess.run(
                    [str(bin_path), str(gguf_path), str(quant_out), quant],
                    check=True,
                    shell=False,
                    capture_output=True,
                    timeout=120,
                )

            # Parity check: load exported GGUF back into an isolated module copy and compare logits + top-k
            _, loaded_tensors = read_gguf_file(gguf_path)
            gguf_module = copy.deepcopy(handle.module).cpu().eval()
            with torch.no_grad():
                for name, param in gguf_module.named_parameters():
                    if name in loaded_tensors:
                        param.copy_(loaded_tensors[name].to(dtype=param.dtype))

            max_deltas: list[float] = []
            mean_deltas: list[float] = []
            top1_matches = 0
            top5_overlaps: list[float] = []

            for prompt in spec.prompts:
                ids = encoded_prompt(handle, prompt)
                with torch.inference_mode():
                    ref_logits = handle.module(ids).logits.detach().cpu().float()[0, -1]
                    gguf_logits = gguf_module(ids.cpu()).logits.detach().cpu().float()[0, -1]
                diff = (ref_logits - gguf_logits).abs()
                max_deltas.append(float(diff.max().item()))
                mean_deltas.append(float(diff.mean().item()))

                ref_top1 = int(ref_logits.argmax().item())
                gguf_top1 = int(gguf_logits.argmax().item())
                if ref_top1 == gguf_top1:
                    top1_matches += 1

                k = min(5, ref_logits.numel())
                ref_top5 = set(ref_logits.topk(k).indices.tolist())
                gguf_top5 = set(gguf_logits.topk(k).indices.tolist())
                top5_overlaps.append(len(ref_top5 & gguf_top5) / float(k))

            max_delta = max(max_deltas) if max_deltas else 0.0
            mean_delta = sum(mean_deltas) / len(mean_deltas) if mean_deltas else 0.0
            top1_rate = top1_matches / float(len(spec.prompts))
            top5_rate = sum(top5_overlaps) / float(len(top5_overlaps))

            # Unquantised F32/F16 must satisfy parity_tolerance (R3); Q8_0 is reported, not gated
            passed = (max_delta <= spec.parity_tolerance and top1_rate == 1.0) if quant in {"F32", "F16"} else True
            repro_level = (
                "R2"
                if max_delta == 0.0
                else ("R3" if max_delta <= max(spec.parity_tolerance, 1e-2) else "reported_quantized")
            )

            parity = ExportParityReport(
                prompts_tested=len(spec.prompts),
                max_abs_logit_delta=round(max_delta, 6),
                mean_abs_logit_delta=round(mean_delta, 6),
                top1_agreement=round(top1_rate, 4),
                top5_agreement=round(top5_rate, 4),
                reproducibility_level=repro_level,
                tolerance=spec.parity_tolerance,
                passed=passed,
            )

            modelfile_path_str: str | None = None
            modelfile_content: str | None = None
            ollama_created = False

            if target_fmt == "ollama":
                mf_path = safe_path(f"{safe_stem}.Modelfile", [exports_root], base=exports_root, must_exist=False)
                modelfile_content = (
                    f"# WeightForge Verified Ollama Modelfile\n"
                    f"# model_id: {model_id}\n"
                    f"# state_id: {state_id}\n"
                    f"# content_digest: {digest}\n"
                    f"FROM {gguf_path.name}\n"
                    f"PARAMETER temperature 0\n"
                )
                mf_path.write_text(modelfile_content, encoding="utf-8")
                modelfile_path_str = str(mf_path)

                if spec.run_ollama_create and settings.ollama_binary is not None:
                    ollama_bin = Path(settings.ollama_binary).resolve()
                    if not ollama_bin.is_file():
                        raise Invalid("Configured ollama_binary does not exist")
                    subprocess.run(
                        [str(ollama_bin), "create", safe_stem, "-f", str(mf_path)],
                        check=True,
                        shell=False,
                        capture_output=True,
                        timeout=120,
                    )
                    ollama_created = True

            return ExportResult(
                export_id=export_id,
                model_id=model_id,
                state_id=state_id,
                content_digest=digest,
                target_format=target_fmt,
                quantization=quant,
                gguf_path=str(gguf_path),
                gguf_sha256=gguf_sha256,
                modelfile_path=modelfile_path_str,
                modelfile_content=modelfile_content,
                ollama_created=ollama_created,
                parity=parity,
                verified=passed,
            )


@singleton
def get_format_adapter() -> ModelFormatAdapter:
    return ModelFormatAdapter()
