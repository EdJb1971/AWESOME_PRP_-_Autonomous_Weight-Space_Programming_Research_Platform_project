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
from weightforge.core.errors import Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.hardware.schemas import LayerInfo
from weightforge.hardware.tensor_loader import get_tensor_loader, validate_checkpoint_path
from weightforge.runtime.adapters import ArchitectureAdapter, get_adapter
from weightforge.runtime.checkpoints import checkpoint_files, read_json, safetensor_metadata, verify_shard_index
from weightforge.runtime.schemas import LoadModelRequest, ModelInfo


def content_digest(module: torch.nn.Module) -> str:
    """Hash dtype, shape and bytes per parameter, then combine sorted named leaves.

    Includes tied parameter names. Raw uint8 views also support bf16 without NumPy conversion.
    Every load hashes actual materialized values, even when the metadata cache matches.
    """
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters(remove_duplicate=False)):
        tensor = parameter.detach().cpu().contiguous()
        leaf = hashlib.sha256()
        leaf.update(json.dumps([str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode())
        leaf.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        digest.update(json.dumps(name).encode() + b"\0" + leaf.digest())
    return digest.hexdigest()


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
    lock: threading.RLock = field(default_factory=threading.RLock)
    applied_manifests: list[dict] = field(default_factory=list)
    expected_digest: str = ""

    def __post_init__(self):
        self.expected_digest = self.base_fingerprint

    def verify_state(self) -> str:
        actual = content_digest(self.module)
        if actual != self.expected_digest:
            raise StateIntegrityError("Live model contents differ from its recorded logical state")
        return actual

    def record_patch(self, manifest: dict) -> None:
        self.applied_manifests.append(manifest)
        self.refresh_state_id()

    def refresh_state_id(self) -> None:
        self.state_id = hashlib.sha256(
            json.dumps([self.base_fingerprint, self.applied_manifests], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.expected_digest = content_digest(self.module)

    def info(self) -> ModelInfo:
        points = self.adapter.hook_points(self.config)
        with self.lock:
            parameter = next(self.module.parameters())
            return ModelInfo(
                model_id=self.model_id,
                model_type=self.adapter.model_type,
                checkpoint_path=str(self.checkpoint_path),
                source_revision=self.source_revision,
                device=str(parameter.device),
                dtype=str(parameter.dtype),
                num_parameters=sum(p.numel() for p in self.module.parameters()),
                parameters=[
                    LayerInfo(name=name, shape=list(p.shape), dtype=str(p.dtype), device=str(p.device), numel=p.numel())
                    for name, p in self.module.named_parameters(remove_duplicate=False)
                ],
                base_fingerprint=self.base_fingerprint,
                state_id=self.state_id,
                content_digest=self.verify_state(),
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
        if estimate > get_settings().max_ram_mb * 1024**2:
            raise Invalid("Config exceeds the configured host memory budget")
        config._attn_implementation = "eager"
        return config, adapter
    except (TypeError, ValueError, AttributeError) as exc:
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
            return [handle.info() for handle in self._handles.values()]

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
        if total_bytes * 3 + psutil.Process().memory_info().rss > settings.max_ram_mb * 1024**2:
            raise Invalid("Checkpoint exceeds remaining host memory budget")
        device = request.device or settings.device or "cpu"
        if device not in {"cpu", "cuda:0", "mps"}:
            raise Invalid("Unsupported model device")
        if device == "cuda:0":
            if not torch.cuda.is_available():
                raise Invalid("CUDA is unavailable")
            if total_bytes * 2 + torch.cuda.memory_allocated() > settings.max_vram_mb * 1024**2:
                raise Invalid("Checkpoint exceeds remaining VRAM budget")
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
                    raise Invalid("Materialized model exceeds memory budget")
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
            fingerprint = content_digest(module)
            state_id = hashlib.sha256(json.dumps([fingerprint, []], separators=(",", ":")).encode()).hexdigest()
            handle = ModelHandle(
                uuid.uuid4().hex, module, tokenizer, config, adapter, directory, fingerprint, state_id, revision
            )
            # Own writable parameter storage; never rely on checkpoint mmap copy-on-write behavior.
            with torch.no_grad():
                for parameter in module.parameters():
                    parameter.data = parameter.detach().clone()
            # Cache is advisory only: never accept a stale file signature as proof of live values.
            cache_dir = settings.data_dir / "fingerprints"
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(json.dumps([signatures, request.dtype], sort_keys=True).encode()).hexdigest()
            cache_path = cache_dir / f"{key}.json"
            cache_path.write_text(json.dumps({"files": signatures, "base_fingerprint": fingerprint}), encoding="utf-8")
            get_tensor_loader().register_live_model(handle, roots=roots, allow_pickle=request.allow_pickle)
            self._handles[handle.model_id] = handle
            return handle
        except (OSError, ValueError, RuntimeError, KeyError, AttributeError, ImportError) as exc:
            if isinstance(exc, Invalid):
                raise
            raise Invalid(f"Unable to load supported local model: {exc}") from exc


@singleton
def get_model_runtime() -> ModelRuntime:
    return ModelRuntime()
