"""Measured-state execution and checksummed local reports/cache; no acceptance gate."""

import hashlib
import json
import os
import platform
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch
from pydantic import ValidationError

from weightforge.activations.real_tracer import model_evidence
from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.datasets.registry import get_dataset_registry, strict_json
from weightforge.evaluation.measure import Measurement
from weightforge.evaluation.schemas import (
    EvaluationRequest,
    EvaluationResult,
    ExecutionCounts,
    MetricObservation,
    PanelResult,
)
from weightforge.runtime.digests import combine_leaves, parameter_digest
from weightforge.runtime.models import get_model_runtime

REPORT_CAP = 4 * 1024**2


def encoded(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def hashed(value) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def evaluation_root() -> Path:
    data = get_settings().data_dir
    return safe_path("evaluations", [data], base=data, must_exist=False)


def evidence(handle, seed):
    result = model_evidence(handle)
    environment = result["environment"]
    environment.pop("torch_initial_seed", None)  # Greedy eval never consumes or mutates global RNG.
    environment.update(
        machine=platform.node(),
        platform=platform.platform(),
        seed=str(seed),
        attention_backend=str(handle.config._attn_implementation),
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        deterministic_warn_only=str(torch.is_deterministic_algorithms_warn_only_enabled()),
        buffer_digest=combine_leaves({name: parameter_digest(value) for name, value in handle.module.named_buffers()}),
        implementation="weightforge-evaluation-v1",
        cuda_version=str(torch.version.cuda),
        cudnn_version=str(torch.backends.cudnn.version()),
        cuda_matmul_tf32=str(torch.backends.cuda.matmul.allow_tf32),
        cudnn_tf32=str(torch.backends.cudnn.allow_tf32),
        cudnn_benchmark=str(torch.backends.cudnn.benchmark),
        interop_threads=str(torch.get_num_interop_threads()),
        evaluation_context_tokens=str(
            min(get_settings().max_evaluation_context_tokens, handle.config.max_position_embeddings)
        ),
    )
    return result


class EvaluationEngine:
    def __init__(self):
        self._lock = threading.RLock()

    def _path(self, name, *, must_exist=False):
        root = evaluation_root()
        return safe_path(name, [root], base=root, must_exist=must_exist)

    def _atomic(self, name, value):
        root = evaluation_root()
        root.mkdir(parents=True, exist_ok=True)
        temporary = self._path(".write-" + uuid.uuid4().hex)
        body = encoded(value)
        if len(body) > REPORT_CAP:
            raise Invalid("Evaluation report exceeds the serialized byte budget")
        try:
            with temporary.open("xb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path(name))
        except OSError as exc:
            raise StateIntegrityError("Unable to store evaluation evidence") from exc
        finally:
            temporary.unlink(missing_ok=True)

    def read(self, evaluation_id):
        if not re.fullmatch(r"[0-9a-f]{32}", evaluation_id):
            raise Invalid("Invalid evaluation ID")
        path = self._path(evaluation_id + ".json", must_exist=True)
        try:
            if not path.is_file():
                raise ValueError("not a regular report")
            with path.open("rb") as stream:
                raw = stream.read(REPORT_CAP + 1)
            if len(raw) > REPORT_CAP:
                raise ValueError("oversize report")
            wrapper = strict_json(raw)
            if set(wrapper) != {"sha256", "report"} or hashed(wrapper["report"]) != wrapper["sha256"]:
                raise ValueError("damaged checksum")
            result = EvaluationResult.model_validate(wrapper["report"])
            if result.evaluation_id != evaluation_id or result.protocol_digest != hashed(result.protocol.model_dump()):
                raise ValueError("identity mismatch")
            return result
        except (OSError, ValueError, TypeError, RecursionError, ValidationError) as exc:
            raise StateIntegrityError("Stored evaluation evidence is damaged") from exc

    def _cached(self, key):
        path = self._path("cache-" + key + ".json")
        if not path.exists():
            return None
        try:
            if not path.is_file():
                raise ValueError("invalid cache entry")
            with path.open("rb") as stream:
                raw = stream.read(1025)
            if len(raw) > 1024:
                raise ValueError("oversize cache entry")
            reference = strict_json(raw)
            if set(reference) != {"evaluation_id"}:
                raise ValueError("invalid cache reference")
            result = self.read(reference["evaluation_id"])
            if result.cache_key != key or result.status != "completed":
                raise ValueError("cache identity mismatch")
            return result.model_copy(update={"cache_hit": True, "request_counts": ExecutionCounts()})
        except (OSError, ValueError, TypeError, RecursionError, NotFound) as exc:
            raise StateIntegrityError("Evaluation cache reference is damaged") from exc

    def run(self, request: EvaluationRequest, *, _allow_test: bool = False) -> EvaluationResult:
        request = EvaluationRequest.model_validate(request)
        if not _allow_test and any(panel.split == "test" for panel in request.protocol.panels):
            raise BudgetExceeded(
                "Locked-test evaluation is only permitted through the explicit final-evaluation action"
            )
        runtime = get_model_runtime()
        # Keep load/unload, weight mutation and this service's publication serialized.
        with runtime._lock:
            handle = runtime.get(request.model_id)
            with handle.lock, self._lock:
                return self._run(handle, request)

    def _run(self, handle, request):
        digest = handle.verify_state("full")  # Always before any cache lookup.
        if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
            raise Invalid("Evaluation requires strict deterministic algorithms")
        if any(
            module.training or module._forward_hooks or module._forward_pre_hooks for module in handle.module.modules()
        ):
            raise Invalid("Evaluation requires eval mode and no external forward hooks")
        protocol = request.protocol
        prepared = []
        counts = ExecutionCounts()
        measurement = Measurement(handle, protocol, counts)
        total = 0
        for panel in protocol.panels:
            _, records = get_dataset_registry().read_verified(panel.dataset_id)
            selected = [(index, record) for index, record in enumerate(records) if record.split == panel.split]
            if not selected:
                raise Invalid("Evaluation split contains no records")
            total += sum(len(record.turns) if record.task == "conversation" else 1 for _, record in selected)
            if total > get_settings().max_evaluation_examples:
                raise Invalid("Evaluation exceeds the configured example/turn budget")
            for _, record in selected:
                measurement.prepare_record(record)
            prepared.append((panel, selected))
        model = evidence(handle, request.seed)
        protocol_digest = hashed(protocol.model_dump())
        identity = dict(
            base_fingerprint=handle.base_fingerprint,
            state_id=handle.state_id,
            content_digest=digest,
            protocol_digest=protocol_digest,
            seed=request.seed,
            source_revision=handle.source_revision,
            **model,
        )
        key = hashed(identity)
        if request.use_cache:
            cached = self._cached(key)
            if cached is not None:
                handle.verify_state("full")
                return cached.model_copy(update={"model_id": handle.model_id})
        root = evaluation_root()
        root.mkdir(parents=True, exist_ok=True)
        if (
            sum(bool(re.fullmatch(r"[0-9a-f]{32}\.json", path.name)) for path in root.iterdir())
            >= get_settings().max_evaluation_reports
        ):
            raise Conflict("Evaluation report capacity reached")
        panels, error_code = [], None
        try:
            for panel, selected in prepared:
                panels.append(measurement.panel(panel, selected))
        except (Invalid, RuntimeError) as exc:
            # No exception message, raw input, generated history or gold text leaves this boundary.
            error_code = "measurement_rejected" if isinstance(exc, Invalid) else "inference_failed"
            for pending, selected in prepared[len(panels) :]:
                panels.append(
                    PanelResult(
                        dataset_id=pending.dataset_id,
                        split=pending.split,
                        role=pending.role,
                        status="failed",
                        metrics={
                            requirement.metric: MetricObservation(
                                value=None,
                                examples=0,
                                missing_reason="Measurement failed or was not executed after an earlier failure",
                            )
                            for requirement in pending.requirements
                        },
                        examples=[],
                        groups={},
                        eligible_records=len(selected),
                        completion_rate=None,
                        token_limit_rate=None,
                    )
                )
        handle.verify_state("full")
        if evidence(handle, request.seed) != model:
            raise StateIntegrityError("Functional model/tokenizer/config evidence changed during evaluation")
        status = (
            "failed" if error_code else "completed" if all(p.status == "completed" for p in panels) else "incomplete"
        )
        result = EvaluationResult(
            evaluation_id=uuid.uuid4().hex,
            cache_key=key,
            status=status,
            decision="descriptive"
            if protocol.decision_rule == "descriptive" and not protocol.required_controls and status == "completed"
            else "inconclusive",
            limitation="Descriptive measurements only. Use controlled comparisons (3.3) for statistical decisions; off-target preservation gates (3.4) are pending. No verified-edit claim.",
            error_code=error_code,
            model_id=handle.model_id,
            **identity,
            protocol=protocol,
            created_at=datetime.now(UTC).isoformat(),
            counts=counts,
            request_counts=counts.model_copy(deep=True),
            panels=panels,
        )
        payload = result.model_dump()
        self._atomic(result.evaluation_id + ".json", {"sha256": hashed(payload), "report": payload})
        if status == "completed":
            self._atomic("cache-" + key + ".json", {"evaluation_id": result.evaluation_id})
        return result


@singleton
def get_evaluation_engine() -> EvaluationEngine:
    return EvaluationEngine()
