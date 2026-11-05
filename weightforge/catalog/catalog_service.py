"""Catalog v2 (Slice 4.3): verified reproducible artifacts, .wfpatch zip export/import, and R1-R4 replay."""

import hashlib
import io
import json
import os
import re
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, or_, select
from starlette.concurrency import run_in_threadpool

from weightforge.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogEntryItem,
    CatalogEntryRecord,
    CatalogRecord,
    CatalogRegistrationRequest,
    CatalogReplayReport,
    CatalogReplayRequest,
    ExperimentArchiveExportRequest,
    ExperimentArchiveSummary,
    ReplayMetricDelta,
)
from weightforge.config import get_settings
from weightforge.core.errors import Conflict, Invalid, NotFound, PayloadTooLarge, StateIntegrityError
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.paths import safe_path
from weightforge.core.singletons import singleton
from weightforge.datasets.registry import strict_json
from weightforge.evaluation.controls import get_comparison_service
from weightforge.evaluation.engine import evidence, get_evaluation_engine
from weightforge.evaluation.regression_matrix import get_regression_service
from weightforge.evaluation.schemas import EvaluationRequest
from weightforge.orchestrator.db_models import init_db, new_session
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker
from weightforge.runtime.models import get_model_runtime
from weightforge.transforms.payloads import blob_root, load_payload, payload_path
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.stack_schemas import PatchRecord


def _validate_zip_archive(zip_path: Path) -> tuple[zipfile.ZipFile, dict[str, zipfile.ZipInfo]]:
    settings = get_settings()
    if not zip_path.is_file() or zip_path.stat().st_size > settings.max_wfpatch_upload_bytes:
        raise PayloadTooLarge("Archive exceeds maximum upload byte budget")
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise Invalid("Uploaded file is not a valid zip archive") from exc

    infos = zf.infolist()
    if not infos or len(infos) > 64:
        zf.close()
        raise Invalid("Zip archive must contain between 1 and 64 entries")

    total_uncompressed = 0
    by_name: dict[str, zipfile.ZipInfo] = {}
    for info in infos:
        name = info.filename
        if (
            not name
            or "/" in name
            or "\\" in name
            or ".." in name
            or ":" in name
            or not re.fullmatch(r"[A-Za-z0-9_.\-]{1,128}", name)
            or not name.endswith((".json", ".safetensors"))
        ):
            zf.close()
            raise Invalid(f"Forbidden or unsafe zip entry name: {name!r}")
        if name in by_name:
            zf.close()
            raise Invalid(f"Duplicate zip entry: {name!r}")
        if info.file_size < 0 or info.compress_size < 0:
            zf.close()
            raise Invalid("Negative zip entry size")
        total_uncompressed += info.file_size
        if total_uncompressed > settings.max_wfpatch_uncompressed_bytes:
            zf.close()
            raise PayloadTooLarge("Archive exceeds maximum uncompressed byte cap")
        compressed = max(1, info.compress_size)
        if info.file_size / compressed > settings.max_wfpatch_compression_ratio:
            zf.close()
            raise PayloadTooLarge("Archive entry exceeds maximum compression ratio (zip-bomb guard)")
        by_name[name] = info
    return zf, by_name


def _read_zip_entry_checked(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    settings = get_settings()
    cap = settings.max_wfpatch_uncompressed_bytes
    chunks = bytearray()
    with zf.open(info, "r") as stream:
        while chunk := stream.read(65536):
            chunks.extend(chunk)
            if len(chunks) > info.file_size or len(chunks) > cap:
                raise PayloadTooLarge("Decompressed zip stream exceeded declared header size or uncompressed cap")
    if len(chunks) != info.file_size:
        raise Invalid("Decompressed zip stream length differs from header")
    return bytes(chunks)


def _archive_root() -> Path:
    data = get_settings().data_dir
    return safe_path("experiment-archives", [data], base=data, must_exist=False)


class CatalogService:
    def __init__(self):
        self._initialized = False

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    @staticmethod
    def _is_verified(record: CatalogEntryRecord) -> bool:
        cond = record.reproduction_conditions if isinstance(record.reproduction_conditions, dict) else {}
        return cond.get("artifact_version") == 1 and cond.get("verification_status") == "verified"

    async def register_patch(self, candidate: CatalogRegistrationRequest) -> CatalogRecord:
        await self.ensure_db()
        if not candidate.regression_id:
            raise FeatureUnavailable(
                "Legacy patch-only catalog registration is unavailable: provide a verified regression_id that passed both controlled target comparison and the off-target preservation gate."
            )
        reg = await run_in_threadpool(get_regression_service().read, candidate.regression_id)
        if (
            not reg.scientific_gate_passed
            or reg.decision != "passed"
            or reg.target_decision != "supported"
            or not reg.comparison_id
        ):
            raise Conflict(
                "Candidate did not pass both controlled target comparison and the off-target regression gate; cannot register as a verified catalog artifact."
            )
        comp = await run_in_threadpool(get_comparison_service().read, reg.comparison_id)
        if comp.decision != "supported" or comp.status != "completed":
            raise Conflict("Underlying controlled comparison is not completed and supported")

        cand_run = next((r for r in comp.runs if r.kind == "candidate"), None)
        base_run = next((r for r in comp.runs if r.kind == "baseline"), None)
        if cand_run is None or base_run is None:
            raise StateIntegrityError("Comparison report is missing baseline or candidate runs")
        patches = list(cand_run.patches) if cand_run.patches else ([cand_run.patch] if cand_run.patch else [])
        if not patches:
            raise StateIntegrityError("Comparison candidate run has no recorded patch manifest")

        # Validate every patch payload and provenance exists and matches content address
        provenance_blobs: dict[str, dict] = {}
        for p in patches:
            await run_in_threadpool(load_payload, p)
            prov_digest = p.provenance.request_digest
            prov_path = safe_path(f"{prov_digest}.json", [blob_root()], base=blob_root())
            prov_raw = prov_path.read_bytes()
            if hashlib.sha256(prov_raw).hexdigest() != prov_digest:
                raise StateIntegrityError("Patch provenance digest mismatch")
            provenance_blobs[prov_digest] = strict_json(prov_raw)

        cand_eval = await run_in_threadpool(get_evaluation_engine().read, cand_run.evaluation_id)
        base_eval = await run_in_threadpool(get_evaluation_engine().read, base_run.evaluation_id)

        hypothesis = candidate.hypothesis
        session_id = candidate.session_id or f"scratch-{reg.model_id}"
        if candidate.session_id:
            sess = await get_lineage_tracker().get_session(candidate.session_id)
            if sess and not hypothesis:
                hypothesis = sess.hypothesis
        if not hypothesis:
            hypothesis = comp.request.protocol.objective or "Verified weight-space transformation"

        primary_claim = comp.claims[0]
        base_score = float(primary_claim.baseline or 0.0)
        cand_score = float(primary_claim.candidate or 0.0)
        delta_score = float(primary_claim.effect or (cand_score - base_score))
        first_patch = patches[0]
        catalog_id = f"cat-{uuid.uuid4().hex[:16]}"
        now = datetime.now(UTC)

        repro = {
            "artifact_version": 1,
            "verification_status": "verified",
            "base_fingerprint": reg.base_fingerprint,
            "state_id": reg.source_state_id,
            "content_digest": reg.source_content_digest,
            "regression_id": reg.regression_id,
            "comparison_id": comp.comparison_id,
            "baseline_evaluation_id": base_eval.evaluation_id,
            "candidate_evaluation_id": cand_eval.evaluation_id,
            "environment": comp.environment,
            "seed": cand_eval.seed,
            "statistics_seed": comp.request.statistics_seed,
            "random_seeds": comp.request.random_seeds,
            "protocol": comp.request.protocol.model_dump(mode="json"),
            "claims": [c.model_dump(mode="json") for c in comp.claims],
            "candidate_evaluation": cand_eval.model_dump(mode="json"),
            "baseline_evaluation": base_eval.model_dump(mode="json"),
            "regression_report": reg.model_dump(mode="json"),
            **(candidate.reproduction_conditions or {}),
        }
        math_def = {
            "patches": [p.model_dump(mode="json") for p in patches],
            "provenance_blobs": provenance_blobs,
            "addressed_elements": comp.addressed_elements,
            "construction_rank": comp.construction_rank,
        }
        reg_matrix = {
            "decision": reg.decision,
            "scientific_gate_passed": reg.scientific_gate_passed,
            "preservation_family_size": reg.preservation_family_size,
            "cells": [cell.model_dump(mode="json") for cell in reg.matrix],
        }
        affected = sorted({p.target_layer for p in patches})

        async with new_session() as db:
            existing = (
                await db.execute(select(CatalogEntryRecord).where(CatalogEntryRecord.patch_id == first_patch.patch_id))
            ).scalar_one_or_none()
            if existing is not None and self._is_verified(existing):
                raise Conflict(f"Patch '{first_patch.patch_id}' is already registered in the catalog")
            entry = CatalogEntryRecord(
                catalog_id=catalog_id,
                patch_id=first_patch.patch_id,
                session_id=session_id,
                patch_name=first_patch.patch_name,
                target_layer=",".join(affected),
                hypothesis=hypothesis,
                transform_category=first_patch.category,
                baseline_score=base_score,
                candidate_score=cand_score,
                delta_vs_baseline=delta_score,
                regression_matrix=reg_matrix,
                mathematical_definition=math_def,
                affected_tensors=affected,
                reproduction_conditions=repro,
                created_at=now,
            )
            db.add(entry)
            await db.commit()

        return self._to_record(entry)

    def _to_record(self, r: CatalogEntryRecord) -> CatalogRecord:
        verified = self._is_verified(r)
        cond = r.reproduction_conditions if isinstance(r.reproduction_conditions, dict) else {}
        return CatalogRecord(
            verification_status="verified" if verified else "legacy_unverified",
            catalog_id=r.catalog_id,
            patch_id=r.patch_id,
            session_id=r.session_id,
            patch_name=r.patch_name,
            target_layer=r.target_layer,
            hypothesis=r.hypothesis,
            transform_category=r.transform_category,
            baseline_score=r.baseline_score or 0.0,
            candidate_score=r.candidate_score or 0.0,
            delta_vs_baseline=r.delta_vs_baseline or 0.0,
            base_fingerprint=cond.get("base_fingerprint") if verified else None,
            state_id=cond.get("state_id") if verified else None,
            content_digest=cond.get("content_digest") if verified else None,
            regression_matrix=r.regression_matrix or {},
            mathematical_definition=r.mathematical_definition or {},
            affected_tensors=r.affected_tensors or [],
            reproduction_conditions=r.reproduction_conditions or {},
            created_at=r.created_at.isoformat() if r.created_at else "",
        )

    async def search_entries(
        self,
        query: str | None = None,
        target_layer: str | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> CatalogEntriesResponse:
        await self.ensure_db()
        async with new_session() as db:
            filters = []
            if target_layer and target_layer.strip():
                filters.append(CatalogEntryRecord.target_layer.ilike(f"%{target_layer.strip()}%"))
            if query and query.strip():
                q_clean = f"%{query.strip()}%"
                filters.append(
                    or_(
                        CatalogEntryRecord.hypothesis.ilike(q_clean),
                        CatalogEntryRecord.patch_name.ilike(q_clean),
                        CatalogEntryRecord.transform_category.ilike(q_clean),
                        CatalogEntryRecord.target_layer.ilike(q_clean),
                    )
                )

            count_stmt = select(func.count()).select_from(CatalogEntryRecord)
            stmt = select(CatalogEntryRecord)
            if filters:
                count_stmt = count_stmt.where(*filters)
                stmt = stmt.where(*filters)

            total = int(await db.scalar(count_stmt) or 0)
            bounded_limit = max(1, min(100, limit))
            bounded_offset = max(0, offset)
            stmt = stmt.order_by(CatalogEntryRecord.created_at.desc()).offset(bounded_offset).limit(bounded_limit)
            res = await db.execute(stmt)
            records = res.scalars().all()

            items = []
            for r in records:
                verified = self._is_verified(r)
                cond = r.reproduction_conditions if isinstance(r.reproduction_conditions, dict) else {}
                items.append(
                    CatalogEntryItem(
                        verification_status="verified" if verified else "legacy_unverified",
                        catalog_id=r.catalog_id,
                        patch_name=r.patch_name,
                        target_layer=r.target_layer,
                        hypothesis=r.hypothesis,
                        transform_category=r.transform_category,
                        baseline_score=r.baseline_score or 0.0,
                        candidate_score=r.candidate_score or 0.0,
                        base_fingerprint=cond.get("base_fingerprint") if verified else None,
                        state_id=cond.get("state_id") if verified else None,
                        content_digest=cond.get("content_digest") if verified else None,
                        created_at=r.created_at.isoformat() if r.created_at else "",
                    )
                )

            return CatalogEntriesResponse(total=total, offset=bounded_offset, limit=bounded_limit, entries=items)

    async def get_entry_by_id(self, catalog_id: str) -> CatalogRecord | None:
        await self.ensure_db()
        async with new_session() as db:
            stmt = select(CatalogEntryRecord).where(CatalogEntryRecord.catalog_id == catalog_id)
            res = await db.execute(stmt)
            r = res.scalar_one_or_none()
            if not r:
                return None
            return self._to_record(r)

    async def export_wfpatch_bytes(self, catalog_id: str) -> bytes:
        record = await self.get_entry_by_id(catalog_id)
        if not record:
            raise NotFound(f"Catalog entry '{catalog_id}' not found")
        if record.verification_status != "verified":
            raise Conflict("Unverified legacy catalog entries cannot be exported as verified .wfpatch artifacts")

        patches = [PatchRecord.model_validate(p) for p in record.mathematical_definition.get("patches", [])]
        if not patches:
            raise StateIntegrityError("Verified catalog record contains no patch manifests")

        manifest_doc = {
            "format": "weightforge-wfpatch-v1",
            "schema_version": 1,
            "catalog_record": record.model_dump(mode="json"),
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "manifest.json", json.dumps(manifest_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
            )
            seen_payloads: set[str] = set()
            seen_prov: set[str] = set()
            for p in patches:
                if p.payload_digest not in seen_payloads:
                    seen_payloads.add(p.payload_digest)
                    p_path = safe_path(payload_path(p.payload_digest), [blob_root()])
                    raw_bytes = p_path.read_bytes()
                    if hashlib.sha256(raw_bytes).hexdigest() != p.payload_digest:
                        raise StateIntegrityError("Stored patch payload failed hash verification during export")
                    zf.writestr(f"payload-{p.payload_digest}.safetensors", raw_bytes)
                prov_digest = p.provenance.request_digest
                if prov_digest not in seen_prov:
                    seen_prov.add(prov_digest)
                    prov_path = safe_path(f"{prov_digest}.json", [blob_root()], base=blob_root())
                    prov_bytes = prov_path.read_bytes()
                    if hashlib.sha256(prov_bytes).hexdigest() != prov_digest:
                        raise StateIntegrityError("Stored patch provenance failed hash verification during export")
                    zf.writestr(f"provenance-{prov_digest}.json", prov_bytes)
        return buf.getvalue()

    async def import_wfpatch_file(self, zip_path: Path, *, target_model_id: str | None = None) -> CatalogRecord:
        await self.ensure_db()
        zf, by_name = await run_in_threadpool(_validate_zip_archive, zip_path)
        try:
            if "manifest.json" not in by_name:
                raise Invalid("Missing manifest.json in .wfpatch archive")
            manifest_raw = await run_in_threadpool(_read_zip_entry_checked, zf, by_name["manifest.json"])
            try:
                manifest_doc = strict_json(manifest_raw)
            except (ValueError, UnicodeError) as exc:
                raise Invalid("Malformed JSON in manifest.json") from exc
            if manifest_doc.get("format") != "weightforge-wfpatch-v1" or manifest_doc.get("schema_version") != 1:
                raise Invalid(
                    "Unsupported or non-wfpatch archive format; experiment archives cannot be imported into the verified catalog"
                )
            record = CatalogRecord.model_validate(manifest_doc.get("catalog_record", {}))
            if record.verification_status != "verified" or not record.base_fingerprint:
                raise Invalid("Archive does not contain a verified catalog artifact")

            # Verify base_fingerprint matches a locally loaded base before anything is written or applied!
            loaded_models = get_model_runtime().list()
            if target_model_id:
                handle = get_model_runtime().get(target_model_id)
                if handle.base_fingerprint != record.base_fingerprint:
                    raise Conflict("Target model base_fingerprint does not match the .wfpatch manifest")
            elif not any(m.base_fingerprint == record.base_fingerprint for m in loaded_models):
                raise Conflict("No locally loaded model matches the .wfpatch base_fingerprint")

            patches = [PatchRecord.model_validate(p) for p in record.mathematical_definition.get("patches", [])]
            if not patches:
                raise Invalid("No patch manifests in .wfpatch")

            # Validate all payload and provenance blobs against their content addresses before writing any file
            staged_payloads: dict[str, bytes] = {}
            staged_provs: dict[str, bytes] = {}
            for p in patches:
                if p.base_fingerprint != record.base_fingerprint:
                    raise Invalid("Patch base_fingerprint mismatch inside .wfpatch")
                pay_entry = f"payload-{p.payload_digest}.safetensors"
                if pay_entry not in by_name:
                    raise Invalid(f"Missing payload blob {pay_entry}")
                pay_bytes = await run_in_threadpool(_read_zip_entry_checked, zf, by_name[pay_entry])
                if hashlib.sha256(pay_bytes).hexdigest() != p.payload_digest:
                    raise StateIntegrityError("Tampered payload blob: SHA-256 does not match content address")
                staged_payloads[p.payload_digest] = pay_bytes

                prov_digest = p.provenance.request_digest
                prov_entry = f"provenance-{prov_digest}.json"
                if prov_entry not in by_name:
                    raise Invalid(f"Missing provenance blob {prov_entry}")
                prov_bytes = await run_in_threadpool(_read_zip_entry_checked, zf, by_name[prov_entry])
                if hashlib.sha256(prov_bytes).hexdigest() != prov_digest:
                    raise StateIntegrityError("Tampered provenance blob: SHA-256 does not match content address")
                staged_provs[prov_digest] = prov_bytes
        finally:
            zf.close()

        # Write verified content-addressed blobs to blob_root
        root = blob_root()
        root.mkdir(parents=True, exist_ok=True)
        for digest, data in staged_payloads.items():
            dest = payload_path(digest)
            if not dest.exists():
                tmp = safe_path(f".import-{uuid.uuid4().hex}.tmp", [root], base=root, must_exist=False)
                try:
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
        for digest, data in staged_provs.items():
            dest = safe_path(f"{digest}.json", [root], base=root, must_exist=False)
            if not dest.exists():
                tmp = safe_path(f".import-{uuid.uuid4().hex}.tmp", [root], base=root, must_exist=False)
                try:
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)

        # Validate safetensors structure of imported payloads
        for p in patches:
            await run_in_threadpool(load_payload, p)

        async with new_session() as db:
            entry = CatalogEntryRecord(
                catalog_id=record.catalog_id,
                patch_id=record.patch_id,
                session_id=record.session_id,
                patch_name=record.patch_name,
                target_layer=record.target_layer,
                hypothesis=record.hypothesis,
                transform_category=record.transform_category,
                baseline_score=record.baseline_score,
                candidate_score=record.candidate_score,
                delta_vs_baseline=record.delta_vs_baseline,
                regression_matrix=record.regression_matrix,
                mathematical_definition=record.mathematical_definition,
                affected_tensors=record.affected_tensors,
                reproduction_conditions=record.reproduction_conditions,
                created_at=datetime.now(UTC),
            )
            await db.merge(entry)
            await db.commit()

        return await self.get_entry_by_id(record.catalog_id)  # type: ignore[return-value]

    async def replay_entry(self, catalog_id: str, request: CatalogReplayRequest) -> CatalogReplayReport:
        record = await self.get_entry_by_id(catalog_id)
        if not record:
            raise NotFound(f"Catalog entry '{catalog_id}' not found")
        if (
            record.verification_status != "verified"
            or not record.base_fingerprint
            or not record.state_id
            or not record.content_digest
        ):
            raise Conflict("Only verified catalog artifacts can be replayed")

        patches = [PatchRecord.model_validate(p) for p in record.mathematical_definition.get("patches", [])]
        if not patches:
            raise StateIntegrityError("Catalog entry has no patch manifests to replay")

        cond = record.reproduction_conditions
        protocol_dict = cond.get("protocol")
        orig_eval_dict = cond.get("candidate_evaluation")
        claims_list = cond.get("claims", [])
        if not protocol_dict or not orig_eval_dict:
            raise StateIntegrityError("Catalog entry is missing recorded evaluation protocol or results")

        return await run_in_threadpool(
            self._replay_sync,
            record,
            patches,
            request,
            protocol_dict,
            orig_eval_dict,
            claims_list,
            cond.get("environment", {}),
            int(cond.get("seed", 0)),
        )

    def _replay_sync(
        self,
        record: CatalogRecord,
        patches: list[PatchRecord],
        request: CatalogReplayRequest,
        protocol_dict: dict,
        orig_eval_dict: dict,
        claims_list: list[dict],
        recorded_env: dict,
        recorded_seed: int,
    ) -> CatalogReplayReport:
        runtime = get_model_runtime()
        manager = get_rollback_manager()
        with runtime._lock:
            handle = runtime.get(request.model_id)
            with handle.lock:
                # 1. Check base_fingerprint and clean unpatched state
                if handle.base_fingerprint != record.base_fingerprint:
                    raise Conflict(
                        "Target model base_fingerprint does not match the catalog artifact's base_fingerprint"
                    )
                if manager.stack(handle.model_id).patches:
                    raise Conflict("Replay requires a clean unpatched base model")
                handle.verify_state("full")

                applied_ids: list[str] = []
                try:
                    # 2. Re-apply the stored values
                    for p in patches:
                        manager.replay(handle.model_id, p)
                        applied_ids.append(p.patch_id)

                    # 3. Full verify of state_id AND content_digest (R1 required)
                    observed_digest = handle.verify_state("full")
                    observed_state_id = handle.state_id
                    if observed_state_id != record.state_id or observed_digest != record.content_digest:
                        raise StateIntegrityError(
                            "Replay failed R1 verification: observed state_id or content_digest differs from artifact"
                        )

                    # 4. Re-run evaluation and compare
                    replay_seed = request.seed if request.seed is not None else recorded_seed
                    eval_req = EvaluationRequest(
                        model_id=handle.model_id,
                        protocol=protocol_dict,
                        seed=replay_seed,
                        use_cache=False,
                    )
                    measured = get_evaluation_engine().run(eval_req)
                finally:
                    for pid in reversed(applied_ids):
                        manager.revert(handle.model_id, pid)
                    handle.verify_state("full")

        current_env = evidence(handle, replay_seed)["environment"]
        env_keys = ("machine", "platform", "device", "dtype", "torch", "transformers", "attention_backend")
        env_matched = (
            all(recorded_env.get(k) == current_env.get(k) for k in env_keys if k in recorded_env)
            and request.simulate_cross_device_logit_delta == 0.0
        )
        seed_matched = replay_seed == recorded_seed

        dtype_str = str(current_env.get("dtype", "float32"))
        r3_tol = 1e-3 if "float32" in dtype_str else 2e-2

        claims_by_key = {(c.get("panel_index", 0), c.get("metric")): c for c in claims_list}
        orig_panels = orig_eval_dict.get("panels", [])
        metric_deltas: list[ReplayMetricDelta] = []
        max_abs_delta = 0.0
        all_r2 = measured.status == "completed" and len(measured.panels) == len(orig_panels)
        all_r3 = measured.status == "completed"
        all_r4 = measured.status == "completed"

        for p_idx, (orig_p, rep_p) in enumerate(zip(orig_panels, measured.panels)):
            orig_metrics = orig_p.get("metrics", {})
            for m_name, rep_obs in rep_p.metrics.items():
                orig_val = orig_metrics.get(m_name, {}).get("value")
                rep_val = rep_obs.value
                if rep_val is not None and request.simulate_cross_device_logit_delta > 0:
                    rep_val = float(rep_val + request.simulate_cross_device_logit_delta)
                if orig_val is None or rep_val is None:
                    delta = None
                    within_r3 = orig_val is None and rep_val is None
                    within_r4 = within_r3
                    if not within_r3:
                        all_r2 = all_r3 = all_r4 = False
                else:
                    delta = abs(float(rep_val) - float(orig_val))
                    max_abs_delta = max(max_abs_delta, delta)
                    if delta > 0.0:
                        all_r2 = False
                    within_r3 = delta <= r3_tol
                    if not within_r3:
                        all_r3 = False
                    claim = claims_by_key.get((p_idx, m_name))
                    cand_ci = claim.get("candidate_ci") if claim else None
                    if cand_ci and len(cand_ci) == 2:
                        within_r4 = float(cand_ci[0]) - 1e-6 <= float(rep_val) <= float(cand_ci[1]) + 1e-6
                    else:
                        within_r4 = within_r3
                    if not within_r4:
                        all_r4 = False

                metric_deltas.append(
                    ReplayMetricDelta(
                        panel_index=p_idx,
                        metric=m_name,
                        original_value=orig_val,
                        replay_value=rep_val,
                        abs_delta=delta,
                        within_r3_tolerance=within_r3,
                        within_r4_ci=within_r4,
                    )
                )
            if request.simulate_cross_device_logit_delta == 0.0 and orig_p.get("examples") != [
                e.model_dump(mode="json") for e in rep_p.examples
            ]:
                all_r2 = False

        if all_r2 and env_matched and seed_matched:
            level = "R1+R2"
        elif all_r3 and not seed_matched and all_r4:
            level = "R1+R4"
        elif all_r3:
            level = "R1+R3"
        elif all_r4:
            level = "R1+R4"
        else:
            level = "R1_only"

        return CatalogReplayReport(
            catalog_id=record.catalog_id,
            model_id=handle.model_id,
            base_fingerprint=record.base_fingerprint,
            expected_state_id=record.state_id,
            observed_state_id=observed_state_id,
            expected_content_digest=record.content_digest,
            observed_content_digest=observed_digest,
            weights_r1=True,
            environment_matched=env_matched,
            seed_matched=seed_matched,
            achieved_level=level,
            outputs_r2=all_r2 and env_matched and seed_matched,
            outputs_r3=all_r3,
            outputs_r4=all_r4,
            max_abs_metric_delta=max_abs_delta,
            r3_tolerance=r3_tol,
            metric_deltas=metric_deltas,
            evaluation_id=measured.evaluation_id,
            replayed_at=datetime.now(UTC).isoformat(),
        )

    async def export_experiment_archive_bytes(self, req: ExperimentArchiveExportRequest) -> bytes:
        lineage = await get_lineage_tracker().get_experiment_lineage(req.session_id)
        if not lineage:
            raise NotFound(f"Experiment session '{req.session_id}' not found")
        eval_doc = (
            (await run_in_threadpool(get_evaluation_engine().read, req.evaluation_id)).model_dump(mode="json")
            if req.evaluation_id
            else None
        )
        comp_doc = (
            (await run_in_threadpool(get_comparison_service().read, req.comparison_id)).model_dump(mode="json")
            if req.comparison_id
            else None
        )
        reg_doc = (
            (await run_in_threadpool(get_regression_service().read, req.regression_id)).model_dump(mode="json")
            if req.regression_id
            else None
        )
        archive_id = f"arch-{uuid.uuid4().hex[:16]}"
        summary = ExperimentArchiveSummary(
            archive_id=archive_id,
            session_id=lineage.session_id,
            hypothesis=lineage.hypothesis,
            status="archived",
            provenance_history_status=req.provenance_history_status,
            step_count=len(lineage.steps),
            evaluation_id=req.evaluation_id,
            comparison_id=req.comparison_id,
            regression_id=req.regression_id,
            created_at=datetime.now(UTC).isoformat(),
        )
        archive_doc = {
            "format": "weightforge-experiment-archive-v1",
            "schema_version": 1,
            "summary": summary.model_dump(mode="json"),
            "lineage": lineage.model_dump(mode="json"),
            "evaluation": eval_doc,
            "comparison": comp_doc,
            "regression": reg_doc,
        }
        body = json.dumps(archive_doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("archive.json", body)
            zf.writestr("checksum.json", json.dumps({"sha256": digest}).encode("utf-8"))
        return buf.getvalue()

    async def import_experiment_archive_file(self, zip_path: Path) -> ExperimentArchiveSummary:
        zf, by_name = await run_in_threadpool(_validate_zip_archive, zip_path)
        try:
            if "archive.json" not in by_name or "checksum.json" not in by_name:
                raise Invalid("Missing archive.json or checksum.json in experiment archive")
            raw_archive = await run_in_threadpool(_read_zip_entry_checked, zf, by_name["archive.json"])
            raw_checksum = await run_in_threadpool(_read_zip_entry_checked, zf, by_name["checksum.json"])
            checksum_doc = strict_json(raw_checksum)
            if hashlib.sha256(raw_archive).hexdigest() != checksum_doc.get("sha256"):
                raise StateIntegrityError("Experiment archive checksum mismatch")
            archive_doc = strict_json(raw_archive)
            if (
                archive_doc.get("format") != "weightforge-experiment-archive-v1"
                or archive_doc.get("schema_version") != 1
            ):
                raise Invalid("Unsupported experiment archive format")
            summary = ExperimentArchiveSummary.model_validate(archive_doc.get("summary", {}))
        finally:
            zf.close()

        root = _archive_root()
        root.mkdir(parents=True, exist_ok=True)
        dest = safe_path(f"{summary.archive_id}.json", [root], base=root, must_exist=False)
        dest.write_bytes(raw_archive)
        return summary

    def get_experiment_archive(self, archive_id: str) -> dict:
        if not re.fullmatch(r"arch-[0-9a-f]{16}", archive_id):
            raise Invalid("Invalid archive ID")
        root = _archive_root()
        path = safe_path(f"{archive_id}.json", [root], base=root, must_exist=True)
        return strict_json(path.read_bytes())


@singleton
def get_catalog_service() -> CatalogService:
    return CatalogService()
