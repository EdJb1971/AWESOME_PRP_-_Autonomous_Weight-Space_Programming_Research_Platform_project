"""One loaded module and tokenizer per model ID. No model-shipped Python executes."""

import hashlib
import json
import math
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import psutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.memory_guard import get_memory_guard
from weightforge.hardware.schemas import LayerInfo
from weightforge.hardware.tensor_loader import get_tensor_loader, validate_checkpoint_path
from weightforge.runtime.adapters import ArchitectureAdapter, get_adapter
from weightforge.runtime.checkpoints import checkpoint_files, read_json, safetensor_metadata, verify_shard_index
from weightforge.runtime.digests import combine_leaves, logical_state_id, model_leaves, parameter_digest
from weightforge.runtime.quantization import attach_quantized_metadata, quantize_tensor_representation
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo


def content_digest(module: torch.nn.Module) -> str:
    return combine_leaves(model_leaves(module))


@dataclass
class ModelHandle:
    model_id: str
    module: torch.nn.Module
    tokenizer: object
    config: object
    adapter: ArchitectureAdapter
    checkpoint_path: Path
    base_fingerprint: str
    state_id: str
    source_revision: str | None = None
    quantization: str = "none"
    lock: threading.RLock = field(default_factory=threading.RLock)
    applied_manifests: list[dict] = field(default_factory=list)
    expected_digest: str = ""

    parameter_hashes: dict[str, str] = field(default_factory=dict)
    state_records: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.parameter_hashes = model_leaves(self.module)
        if combine_leaves(self.parameter_hashes) != self.base_fingerprint:
            raise StateIntegrityError("Initial model differs from its base fingerprint")
        self.expected_digest = self.base_fingerprint
        self.state_records[self.state_id] = self.base_fingerprint

    def verify_state(self, mode="full", names=None) -> str:
        with self.lock:
            if mode == "full":
                actual = model_leaves(self.module)
            else:
                actual = {name: parameter_digest(self.module.get_parameter(name)) for name in (names or [])}
            corrupt = sorted(name for name, digest in actual.items() if self.parameter_hashes.get(name) != digest)
            if mode == "full":
                corrupt += sorted(set(self.parameter_hashes) - set(actual))
            if corrupt:
                raise StateIntegrityError("Corrupted live parameter(s): " + ", ".join(corrupt[:32]))
            root = combine_leaves(self.parameter_hashes)
            if self.state_records.get(self.state_id) != root or root != self.expected_digest:
                raise StateIntegrityError("Logical state/content record is inconsistent")
            return root

    def commit_state(self, manifests: list[dict], expected_values: dict[str, torch.Tensor]):
        leaves = dict(self.parameter_hashes)
        parameters = dict(self.module.named_parameters(remove_duplicate=False))
        for name, value in expected_values.items():
            expected = parameter_digest(value)
            actual = parameter_digest(parameters[name])
            if actual != expected:
                raise StateIntegrityError(f"Live write differs from stored values: {name}")
            for alias, parameter in parameters.items():
                if parameter is parameters[name]:
                    leaves[alias] = expected
        root = combine_leaves(leaves)
        state_id = logical_state_id(self.base_fingerprint, manifests)
        if state_id in self.state_records and self.state_records[state_id] != root:
            raise StateIntegrityError("Previously recorded logical state has different contents")
        self.parameter_hashes = leaves
        self.applied_manifests = manifests
        self.state_id, self.expected_digest = state_id, root
        self.state_records[state_id] = root
        self.verify_state("fast", list(expected_values))

    def ledger_snapshot(self):
        return (
            dict(self.parameter_hashes),
            list(self.applied_manifests),
            self.state_id,
            self.expected_digest,
            dict(self.state_records),
        )

    def restore_ledger(self, snapshot):
        self.parameter_hashes, self.applied_manifests, self.state_id, self.expected_digest, self.state_records = (
            snapshot
        )

    def info(self, *, diagnostic=False) -> ModelInfo:
        points = self.adapter.hook_points(self.config)
        with self.lock:
            error = None
            try:
                digest = self.verify_state()
            except StateIntegrityError as exc:
                if not diagnostic:
                    raise
                error, digest = str(exc), content_digest(self.module)
            parameter = next(self.module.parameters())
            return ModelInfo(
                model_id=self.model_id,
                model_type=self.adapter.model_type,
                checkpoint_path=str(self.checkpoint_path),
                source_revision=self.source_revision,
                device=str(parameter.device),
                dtype=str(parameter.dtype),
                quantization=self.quantization,  # type: ignore[arg-type]
                num_parameters=sum(p.numel() for p in self.module.parameters()),
                parameters=[
                    LayerInfo(name=name, shape=list(p.shape), dtype=str(p.dtype), device=str(p.device), numel=p.numel())
                    for name, p in self.module.named_parameters(remove_duplicate=False)
                ],
                base_fingerprint=self.base_fingerprint,
                state_id=self.state_id,
                content_digest=digest,
                integrity="corrupted" if error else "verified",
                integrity_error=error,
                hook_points={name: point.module_path for name, point in points.items()},
                hook_kinds={name: point.kind for name, point in points.items()},
            )


def validate_config(directory: Path, roots: list[Path]):
    if (directory / "adapter_config.json").exists():
        raise Invalid("Adapter-only checkpoints are not supported by the base-model loader")
    raw = read_json(safe_path(directory / "config.json", roots))
    adapter = get_adapter(raw.get("model_type", ""))
    for name in ("config.json", "tokenizer_config.json"):
        path = directory / name
        if path.exists():
            data = read_json(safe_path(path, roots))
            if "auto_map" in data or "custom_pipelines" in data:
                raise Invalid("Model-shipped custom code / auto_map is not supported")
            for key, value in data.items():
                if key.endswith("_file") and value is not None:
                    if not isinstance(value, str) or Path(value).name != value or "\\" in value or ":" in value:
                        raise Invalid("Tokenizer file references must name a local sidecar")
                    safe_path(value, roots, base=directory)
            tokenizer_class = data.get("tokenizer_class")
            if tokenizer_class is not None and (
                not isinstance(tokenizer_class, str)
                or tokenizer_class
                not in {
                    "GPT2Tokenizer",
                    "GPT2TokenizerFast",
                    "LlamaTokenizer",
                    "LlamaTokenizerFast",
                    "Qwen2Tokenizer",
                    "Qwen2TokenizerFast",
                    "PreTrainedTokenizerFast",
                    "TokenizersBackend",
                }
            ):
                raise Invalid("Unsupported custom tokenizer class")
    if "quantization_config" in raw:
        raise Invalid("Quantized loading is not available until Phase 7")
    expected_class = {"gpt2": "GPT2LMHeadModel", "llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM"}
    if raw.get("architectures") and raw["architectures"] != [expected_class[adapter.model_type]]:
        raise Invalid("Unsupported custom model architecture")
    try:
        config = AutoConfig.for_model(**raw)
        for name, ceiling in {
            "num_hidden_layers": 128,
            "hidden_size": 8192,
            "num_attention_heads": 256,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "intermediate_size": 65536,
        }.items():
            value = getattr(config, name, None)
            if value is not None and (type(value) is not int or not 1 <= value <= ceiling):
                raise Invalid(f"Config {name} exceeds supported limits")
        if config.hidden_size % config.num_attention_heads:
            raise Invalid("Hidden size must be divisible by attention heads")
        dtype = raw.get("dtype", raw.get("torch_dtype", "float32"))
        if dtype not in {"float32", "float16", "bfloat16", None}:
            raise Invalid("Unsupported config dtype")
        # Conservative pre-construction bound, including GPT-2's per-block causal masks.
        width, layers = config.hidden_size, config.num_hidden_layers
        intermediate = getattr(config, "intermediate_size", None) or getattr(config, "n_inner", None) or 4 * width
        if type(intermediate) is not int or not 1 <= intermediate <= 65536:
            raise Invalid("Unsupported intermediate dimension")
        estimate = 4 * (2 * config.vocab_size * width + layers * (4 * width**2 + 3 * width * intermediate))
        if adapter.model_type == "gpt2":
            estimate += layers * config.max_position_embeddings**2
        est_mb = estimate / (1024**2)
        if estimate > get_settings().max_ram_mb * 1024**2:
            raise Conflict(
                f"Config exceeds the configured host memory budget (estimated {est_mb:.3f} MB > ceiling {get_settings().max_ram_mb:.3f} MB)"
            )
        config._attn_implementation = "eager"
        return config, adapter
    except (TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, Conflict):
            raise
        raise Invalid(f"Invalid model configuration: {exc}") from exc


class ModelRuntime:
    def __init__(self):
        self._handles: dict[str, ModelHandle] = {}
        self._lock = threading.RLock()

    def get(self, model_id: str) -> ModelHandle:
        with self._lock:
            if model_id not in self._handles:
                raise NotFound(f"Loaded model {model_id!r} not found")
            return self._handles[model_id]

    def list(self) -> list[ModelInfo]:
        with self._lock:
            return [handle.info(diagnostic=True) for handle in self._handles.values()]

    def unload(self, model_id: str) -> None:
        with self._lock:
            handle = self.get(model_id)
            with handle.lock:
                get_tensor_loader().forget_model(model_id)
                del self._handles[model_id]

    def load(self, request: LoadModelRequest) -> ModelHandle:
        # Serialize admission and publication so concurrent loads cannot bypass the budget.
        request = LoadModelRequest.model_validate(request)
        with self._lock:
            return self._load(request)

    def _load(self, request: LoadModelRequest) -> ModelHandle:
        settings = get_settings()
        revision = None
        if request.hf_id:
            from huggingface_hub import snapshot_download

            cache = settings.data_dir / "model-cache"
            cache.mkdir(parents=True, exist_ok=True)
            roots = [cache]
            try:
                directory = Path(
                    snapshot_download(
                        request.hf_id,
                        revision=request.revision,
                        cache_dir=cache,
                        allow_patterns=["config.json", "tokenizer_config.json"],
                    )
                )
                validate_config(directory, roots)  # before downloading weight payloads
                directory = Path(
                    snapshot_download(
                        request.hf_id,
                        revision=directory.name,
                        cache_dir=cache,
                        allow_patterns=[
                            "*.safetensors",
                            "*.safetensors.index.json",
                            "config.json",
                            "tokenizer*",
                            "vocab.json",
                            "merges.txt",
                            "special_tokens_map.json",
                            "added_tokens.json",
                            "generation_config.json",
                        ],
                    )
                )
                revision = directory.name
            except (OSError, ValueError) as exc:
                if isinstance(exc, Invalid):
                    raise
                raise Invalid("Unable to download the explicitly requested Hub model") from exc
        else:
            directory = validate_checkpoint_path(request.checkpoint_path)
            roots = [directory]
        if not directory.is_dir():
            raise Invalid("Loading requires a directory containing config, tokenizer and checkpoint")
        config, adapter = validate_config(directory, roots)
        # HF reads known local sidecars internally. Validate every immediate file/link before delegation.
        entries = list(directory.iterdir())
        if len(entries) > 2048:
            raise Invalid("Too many model directory entries")
        for path in entries:
            resolved = safe_path(path, roots)
            if path.suffix in {".json", ".txt", ".model"} and resolved.stat().st_size > 64 * 1024**2:
                raise Invalid("Tokenizer/metadata sidecar exceeds size limit")
        files = checkpoint_files(directory, allow_pickle=request.allow_pickle, roots=roots)
        safe = all(p.suffix == ".safetensors" for p in files)
        metadata, signatures = safetensor_metadata(files) if safe else ({}, [])
        if safe:
            verify_shard_index(directory, metadata, roots)
        if not safe:
            signatures = [{"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in files]
        total_bytes = sum(p.stat().st_size for p in files)
        device = request.device or settings.device or "cpu"
        if device not in {"cpu", "cuda:0", "mps"}:
            raise Invalid("Unsupported model device")
        get_memory_guard().admit_allocation(total_bytes * 2, device=device, context="model load")
        if total_bytes * 3 + psutil.Process().memory_info().rss > settings.max_ram_mb * 1024**2:
            est_mb = (total_bytes * 3) / (1024**2)
            raise Conflict(
                f"Checkpoint exceeds remaining host memory budget (estimated {est_mb:.3f} MB > ceiling {settings.max_ram_mb:.3f} MB)"
            )
        if device == "cuda:0":
            if not torch.cuda.is_available():
                raise Invalid("CUDA is unavailable")
            if total_bytes * 2 + torch.cuda.memory_allocated() > settings.max_vram_mb * 1024**2:
                est_vram = (total_bytes * 2) / (1024**2)
                raise Conflict(
                    f"Checkpoint exceeds remaining VRAM budget (estimated {est_vram:.3f} MB > ceiling {settings.max_vram_mb:.3f} MB)"
                )
        if device == "mps" and not torch.backends.mps.is_available():
            raise Invalid("MPS is unavailable")
        try:
            if not any((directory / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json")):
                raise Invalid("Missing local tokenizer files")
            tokenizer_config = directory / "tokenizer_config.json"
            declared_tokenizer = (
                read_json(safe_path(tokenizer_config, roots)).get("tokenizer_class")
                if tokenizer_config.exists()
                else None
            )
            tokenizer_loader = (
                PreTrainedTokenizerFast
                if declared_tokenizer in {"TokenizersBackend", "PreTrainedTokenizerFast"}
                else AutoTokenizer
            )
            tokenizer = tokenizer_loader.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
            if len(tokenizer) > config.vocab_size:
                raise Invalid("Tokenizer vocabulary exceeds model vocabulary")
            # This creates only metadata; from_pretrained below uses HF's meta materialization,
            # which also correctly constructs non-persistent buffers (e.g. GPT-2 causal masks).
            with torch.device("meta"):
                expected = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
            pickle_state = None
            if not safe:
                pickle_state = {}
                for path in files:
                    for name, tensor in get_tensor_loader()._pickle_state(path).items():
                        if name in pickle_state:
                            raise Invalid(f"Duplicate checkpoint parameter: {name}")
                        pickle_state[name] = tensor
                metadata = {name: (list(t.shape), str(t.dtype), None) for name, t in pickle_state.items()}
            if metadata:
                state = expected.state_dict()
                canonical_metadata = {}
                for name, (shape, dtype, _) in metadata.items():
                    canonical = name
                    if adapter.model_type == "gpt2" and not name.startswith(("transformer.", "lm_head.")):
                        canonical = "transformer." + name
                    # Original GPT-2 safetensors contain obsolete causal-mask buffers.
                    # Current HF constructs its own masks and explicitly ignores these keys.
                    mask = re.fullmatch(r"transformer\.h\.(\d+)\.attn\.bias", canonical)
                    if mask and int(mask[1]) < config.num_hidden_layers:
                        if shape != [1, 1, config.max_position_embeddings, config.max_position_embeddings]:
                            raise Invalid("Invalid legacy GPT-2 causal-mask shape")
                        continue
                    if canonical in canonical_metadata:
                        raise Invalid(f"Duplicate canonical checkpoint tensor: {canonical}")
                    canonical_metadata[canonical] = (shape, dtype)
                    if canonical not in state or list(state[canonical].shape) != shape:
                        raise Invalid(f"Unexpected checkpoint tensor or shape: {name}")
                    if dtype not in {"F32", "F16", "BF16", "torch.float32", "torch.float16", "torch.bfloat16"}:
                        raise Invalid(f"Unsupported checkpoint dtype: {dtype}")
                required = {name for name, _ in expected.named_parameters()}
                # HF safetensors omit tied aliases, but the unique parameter must exist.
                missing = required - canonical_metadata.keys()
                if missing:
                    raise Invalid(f"Missing checkpoint parameters: {sorted(missing)[:8]}")
                if sum(math.prod(v[0]) for v in metadata.values()) * 4 > settings.max_ram_mb * 1024**2:
                    est_mat_mb = (sum(math.prod(v[0]) for v in metadata.values()) * 4) / (1024**2)
                    raise Conflict(
                        f"Materialized model exceeds memory budget (estimated {est_mat_mb:.3f} MB > ceiling {settings.max_ram_mb:.3f} MB)"
                    )
            model_class = type(expected)
            del expected
            module, info = model_class.from_pretrained(
                directory if safe else None,
                config=config,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=safe,
                weights_only=True,
                dtype=getattr(torch, request.dtype),
                attn_implementation="eager",
                output_loading_info=True,
                **({"state_dict": pickle_state} if pickle_state is not None else {}),
            )
            if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise Invalid("Checkpoint does not exactly match the supported architecture")
            module = module.to(device).eval()
            for point in adapter.hook_points(config).values():
                module.get_submodule(point.module_path)
            # Own writable parameter storage; never rely on checkpoint mmap copy-on-write behavior.
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.data = parameter.detach().clone()
                    if request.quantization in {"8bit", "4bit"}:
                        packed, scales, deq = quantize_tensor_representation(parameter.data, request.quantization)
                        parameter.data.copy_(deq)
                        attach_quantized_metadata(parameter, packed, scales, request.quantization)
            fingerprint = content_digest(module)
            state_id = hashlib.sha256(json.dumps([fingerprint, []], separators=(",", ":")).encode()).hexdigest()
            handle = ModelHandle(
                uuid.uuid4().hex,
                module,
                tokenizer,
                config,
                adapter,
                directory,
                fingerprint,
                state_id,
                revision,
                request.quantization,
            )
            # Cache is advisory only: never accept a stale file signature as proof of live values.
            cache_dir = settings.data_dir / "fingerprints"
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                json.dumps([signatures, request.dtype, request.quantization], sort_keys=True).encode()
            ).hexdigest()
            cache_path = cache_dir / f"{key}.json"
            cache_path.write_text(json.dumps({"files": signatures, "base_fingerprint": fingerprint}), encoding="utf-8")
            get_tensor_loader().register_live_model(handle, roots=roots, allow_pickle=request.allow_pickle)
            self._handles[handle.model_id] = handle
            return handle
        except (OSError, ValueError, RuntimeError, KeyError, AttributeError, ImportError) as exc:
            if isinstance(exc, (Invalid, Conflict)):
                raise
            raise Invalid(f"Unable to load supported local model: {exc}") from exc


@singleton
def get_model_runtime() -> ModelRuntime:
    return ModelRuntime()
