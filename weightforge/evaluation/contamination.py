"""Contamination controls: cross-split group checks, frozen confirmatory protocols, and locked-test exposure gates."""

import re
import sqlite3
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field, model_validator

from weightforge.benchmarks.leakage_guard import get_leakage_guard
from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, StateIntegrityError
from weightforge.core.singletons import singleton
from weightforge.datasets.registry import get_dataset_registry, strict_json
from weightforge.datasets.schemas import Split
from weightforge.evaluation.control_schemas import ComparisonRequest, ComparisonResult
from weightforge.evaluation.controls import comparison_protocol_digest, get_comparison_service
from weightforge.evaluation.engine import evaluation_root, get_evaluation_engine, hashed
from weightforge.evaluation.schemas import EvaluationProtocol, Hash, StrictModel


class FrozenProtocolRequest(StrictModel):
    schema_version: Literal[1] = 1
    protocol: EvaluationProtocol
    random_seeds: list[int] = Field(default_factory=lambda: list(range(20)), min_length=19, max_length=256)
    statistics_seed: int = Field(0, strict=True, ge=0, le=2**32 - 1)
    resamples: int = Field(1999, strict=True, ge=999, le=9999)
    alpha: float = Field(0.05, strict=True, gt=0, le=0.05)
    candidate_count: int = Field(1, strict=True, ge=1, le=10000)
    feedback_evaluations: int = Field(0, strict=True, ge=0, le=1000000)
    norm_relative_tolerance: float = Field(1e-4, strict=True, ge=0, le=0.05)

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def validate_test_panels(self):
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.random_seeds):
            raise ValueError("Control seeds must be strict uint32 integers")
        if len(set(self.random_seeds)) != len(self.random_seeds):
            raise ValueError("Control seeds must be distinct")
        if not any(panel.split == "test" for panel in self.protocol.panels):
            raise ValueError("Confirmatory frozen protocols must declare at least one locked test panel")
        return self


class FrozenProtocolInfo(StrictModel):
    schema_version: Literal[1] = 1
    freeze_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    protocol_digest: Hash
    request_digest: Hash
    request: FrozenProtocolRequest
    created_at: str


class DatasetSplitLeakage(StrictModel):
    dataset_id: Hash
    overlapping_group_count: int
    overlapping_splits: list[str]
    contaminated: bool


class FinalEvaluationRequest(StrictModel):
    schema_version: Literal[1] = 1
    freeze_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    model_id: str = Field(min_length=1, max_length=128)
    patch_id: str = Field(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    allow_group_overlap_override: bool = Field(False, strict=True)
    derivation_splits_used: list[Split] = Field(default_factory=lambda: ["dev"], max_length=3)

    @model_validator(mode="before")
    @classmethod
    def strict_version(cls, value):
        if isinstance(value, dict) and "schema_version" in value and type(value["schema_version"]) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @model_validator(mode="after")
    def check_derivation_splits(self):
        if "test" in self.derivation_splits_used:
            raise ValueError(
                "Learned directions, probes and editing examples must use development data, never locked test targets"
            )
        if len(set(self.derivation_splits_used)) != len(self.derivation_splits_used):
            raise ValueError("Duplicate derivation split declarations")
        return self


class FinalEvaluationReport(StrictModel):
    schema_version: Literal[1] = 1
    final_evaluation_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    freeze_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    protocol_digest: Hash
    request_digest: Hash
    model_id: str
    patch_id: str
    base_fingerprint: Hash
    source_state_id: Hash
    source_content_digest: Hash
    candidate_count: int
    feedback_evaluations: int
    derivation_splits_used: list[Split]
    group_overlap_override: bool
    contaminated: bool
    clean_held_out: bool
    split_leakage: list[DatasetSplitLeakage]
    exposures_used: dict[str, int]
    exposure_cap: int
    comparison_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    comparison: ComparisonResult
    decision: Literal["supported", "rejected", "inconclusive", "descriptive"]
    confirmatory_claim_valid: bool
    catalog_eligible: Literal[False] = False
    created_at: str
    limitation: str


def check_dataset_group_leakage(dataset_id: str) -> DatasetSplitLeakage:
    _, records = get_dataset_registry().read_verified(dataset_id)
    group_splits: dict[str, set[str]] = {}
    for record in records:
        if record.group_id is not None:
            group_splits.setdefault(record.group_id, set()).add(record.split)
    overlapping_pairs: set[str] = set()
    overlapping_groups = 0
    for splits in group_splits.values():
        if len(splits) > 1:
            overlapping_groups += 1
            ordered = sorted(splits)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    overlapping_pairs.add(f"{ordered[i]}↔{ordered[j]}")
    return DatasetSplitLeakage(
        dataset_id=dataset_id,
        overlapping_group_count=overlapping_groups,
        overlapping_splits=sorted(overlapping_pairs),
        contaminated=overlapping_groups > 0,
    )


def frozen_policy_digest(req: FrozenProtocolRequest) -> str:
    comparison_placeholder = ComparisonRequest(
        model_id="frozen",
        patch_id="00000000-0000-0000-0000-000000000000",
        protocol=req.protocol,
        random_seeds=req.random_seeds,
        statistics_seed=req.statistics_seed,
        resamples=req.resamples,
        alpha=req.alpha,
        candidate_count=req.candidate_count,
        feedback_evaluations=req.feedback_evaluations,
        norm_relative_tolerance=req.norm_relative_tolerance,
        confirmatory=False,
    )
    return comparison_protocol_digest(comparison_placeholder)


class ContaminationService:
    def _sqlite_path(self):
        return get_leakage_guard()._sqlite_path()

    def _ensure_frozen_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS frozen_protocols (
                freeze_id VARCHAR(32) PRIMARY KEY,
                protocol_digest VARCHAR(64) NOT NULL,
                request_digest VARCHAR(64) NOT NULL UNIQUE,
                payload_json TEXT NOT NULL,
                created_at DATETIME
            )
            """
        )

    def freeze_protocol(self, raw_request) -> FrozenProtocolInfo:
        req = FrozenProtocolRequest.model_validate(raw_request)
        for panel in req.protocol.panels:
            _, records = get_dataset_registry().read_verified(panel.dataset_id)
            if not any(record.split == panel.split for record in records):
                raise Invalid("Frozen protocol panel split is empty")
        req_digest = hashed(req.model_dump())
        pol_digest = frozen_policy_digest(req)
        db_path = self._sqlite_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 30000")
            self._ensure_frozen_table(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT payload_json FROM frozen_protocols WHERE request_digest = ?",
                    (req_digest,),
                ).fetchone()
                if existing:
                    conn.execute("COMMIT")
                    return FrozenProtocolInfo.model_validate(strict_json(existing[0].encode("utf-8")))
                info = FrozenProtocolInfo(
                    freeze_id=uuid.uuid4().hex,
                    protocol_digest=pol_digest,
                    request_digest=req_digest,
                    request=req,
                    created_at=datetime.now(UTC).isoformat(),
                )
                payload = info.model_dump()
                from weightforge.evaluation.engine import encoded

                conn.execute(
                    "INSERT INTO frozen_protocols (freeze_id, protocol_digest, request_digest, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        info.freeze_id,
                        info.protocol_digest,
                        info.request_digest,
                        encoded(payload).decode("utf-8"),
                        info.created_at,
                    ),
                )
                conn.execute("COMMIT")
                return info
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def get_frozen_protocol(self, freeze_id: str) -> FrozenProtocolInfo:
        if not re.fullmatch(r"[0-9a-f]{32}", freeze_id):
            raise Invalid("Invalid freeze ID")
        db_path = self._sqlite_path()
        if not db_path.exists():
            raise NotFound("Frozen protocol not found")
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            self._ensure_frozen_table(conn)
            row = conn.execute(
                "SELECT payload_json, protocol_digest, request_digest FROM frozen_protocols WHERE freeze_id = ?",
                (freeze_id,),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            raise NotFound("Frozen protocol not found")
        try:
            info = FrozenProtocolInfo.model_validate(strict_json(row[0].encode("utf-8")))
            if (
                info.freeze_id != freeze_id
                or info.request_digest != row[2]
                or info.request_digest != hashed(info.request.model_dump())
                or info.protocol_digest != row[1]
                or info.protocol_digest != frozen_policy_digest(info.request)
            ):
                raise ValueError("Frozen protocol identity mismatch")
            return info
        except Exception as exc:
            raise StateIntegrityError("Stored frozen protocol is damaged") from exc

    def read_final(self, final_evaluation_id: str) -> FinalEvaluationReport:
        if not re.fullmatch(r"[0-9a-f]{32}", final_evaluation_id):
            raise Invalid("Invalid final evaluation ID")
        engine = get_evaluation_engine()
        path = engine._path("final-" + final_evaluation_id + ".json", must_exist=True)
        try:
            if not path.is_file():
                raise ValueError("not a regular file")
            with path.open("rb") as stream:
                raw = stream.read(4 * 1024**2 + 1)
            if len(raw) > 4 * 1024**2:
                raise ValueError("oversize report")
            wrapper = strict_json(raw)
            if set(wrapper) != {"sha256", "report"} or hashed(wrapper["report"]) != wrapper["sha256"]:
                raise ValueError("checksum mismatch")
            report = FinalEvaluationReport.model_validate(wrapper["report"])
            if report.final_evaluation_id != final_evaluation_id:
                raise ValueError("identity mismatch")
            return report
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise StateIntegrityError("Final evaluation report is damaged") from exc

    def run_final(self, raw_request) -> FinalEvaluationReport:
        req = FinalEvaluationRequest.model_validate(raw_request)
        frozen = self.get_frozen_protocol(req.freeze_id)
        unique_datasets = sorted({panel.dataset_id for panel in frozen.request.protocol.panels})
        leakage = [check_dataset_group_leakage(ds_id) for ds_id in unique_datasets]
        has_overlap = any(item.contaminated for item in leakage)
        if has_overlap and not req.allow_group_overlap_override:
            raise Conflict(
                "Declared related-example groups overlap across splits; resolve split leakage or explicitly set allow_group_overlap_override=true (which records the evaluation as contaminated)"
            )
        root = evaluation_root()
        if root.exists() and len(list(root.glob("final-*.json"))) >= get_settings().max_evaluation_reports:
            raise Conflict("Final evaluation report capacity reached")

        # Validate model and active patch before consuming locked-test exposure budget
        from weightforge.runtime.models import get_model_runtime
        from weightforge.transforms.rollback_manager import get_rollback_manager

        runtime = get_model_runtime()
        with runtime._lock:
            source = runtime.get(req.model_id)
            with source.lock:
                source.verify_state("full")
                stack = get_rollback_manager().stack(source.model_id)
                if len(stack.patches) != 1 or stack.patches[0].patch_id != req.patch_id:
                    raise Conflict(
                        "Final evaluations currently require exactly one active candidate patch on the original base"
                    )
                base_fingerprint = source.base_fingerprint

        # Atomically check and increment exposure for each locked test dataset against this model lineage
        guard = get_leakage_guard()
        test_datasets = sorted({panel.dataset_id for panel in frozen.request.protocol.panels if panel.split == "test"})
        exposures_used: dict[str, int] = {}
        exposure_cap = get_settings().max_test_exposures
        for ds_id in test_datasets:
            count, exposure_cap = guard.increment_exposure_sync(base_fingerprint, ds_id, "test")
            exposures_used[ds_id] = count

        comp_req = ComparisonRequest(
            model_id=req.model_id,
            patch_id=req.patch_id,
            protocol=frozen.request.protocol,
            random_seeds=frozen.request.random_seeds,
            statistics_seed=frozen.request.statistics_seed,
            resamples=frozen.request.resamples,
            alpha=frozen.request.alpha,
            candidate_count=frozen.request.candidate_count,
            feedback_evaluations=frozen.request.feedback_evaluations,
            norm_relative_tolerance=frozen.request.norm_relative_tolerance,
            confirmatory=False,
        )
        comparison = get_comparison_service().run(comp_req, _allow_test=True)
        contaminated = has_overlap
        clean_held_out = not contaminated
        confirmatory_valid = clean_held_out and comparison.status == "completed" and comparison.decision == "supported"
        limitation = (
            "Contaminated held-out evaluation: related-example groups overlapped across splits under researcher override; cannot support a clean held-out claim."
            if contaminated
            else "Locked-test final evaluation recorded under frozen protocol and atomic exposure cap. Prior candidate/feedback counts remain researcher-declared until 6.2; catalog registration ships in 4.3."
        )
        report = FinalEvaluationReport(
            final_evaluation_id=uuid.uuid4().hex,
            freeze_id=frozen.freeze_id,
            protocol_digest=frozen.protocol_digest,
            request_digest=hashed(req.model_dump()),
            model_id=comparison.model_id,
            patch_id=req.patch_id,
            base_fingerprint=comparison.base_fingerprint,
            source_state_id=comparison.source_state_id,
            source_content_digest=comparison.source_content_digest,
            candidate_count=frozen.request.candidate_count,
            feedback_evaluations=frozen.request.feedback_evaluations,
            derivation_splits_used=req.derivation_splits_used,
            group_overlap_override=req.allow_group_overlap_override,
            contaminated=contaminated,
            clean_held_out=clean_held_out,
            split_leakage=leakage,
            exposures_used=exposures_used,
            exposure_cap=exposure_cap,
            comparison_id=comparison.comparison_id,
            comparison=comparison,
            decision=comparison.decision,
            confirmatory_claim_valid=confirmatory_valid,
            created_at=datetime.now(UTC).isoformat(),
            limitation=limitation,
        )
        payload = report.model_dump()
        get_evaluation_engine()._atomic(
            "final-" + report.final_evaluation_id + ".json", {"sha256": hashed(payload), "report": payload}
        )
        return report


@singleton
def get_contamination_service() -> ContaminationService:
    return ContaminationService()
