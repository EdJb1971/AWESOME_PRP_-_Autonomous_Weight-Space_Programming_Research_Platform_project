import datetime
import logging
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy import or_, select
from backend.src.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogEntryItem,
    CatalogEntryRecord,
    CatalogRecord,
    CatalogRegistrationRequest,
    DuplicateCatalogEntryError,
)
from backend.src.orchestrator.db_models import (
    LineageStepRecord,
    SessionRecord,
    async_session_factory,
    init_db,
)
from backend.src.transforms.rollback_manager import get_rollback_manager

logger = logging.getLogger(__name__)


class ICatalogRegistry:
    """Authoritative interface contract for Transformation Catalog Registry."""

    async def register_patch(
        self, candidate: CatalogRegistrationRequest
    ) -> CatalogRecord:
        raise NotImplementedError


class CatalogService(ICatalogRegistry):
    """Indexes verified transformations with provenance, regression scores, and reproduction seeds."""

    def __init__(self):
        self._initialized = False
        self.rollback_mgr = get_rollback_manager()

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    async def register_patch(
        self, candidate: CatalogRegistrationRequest
    ) -> CatalogRecord:
        await self.ensure_db()
        async with async_session_factory() as db:
            existing_query = select(CatalogEntryRecord).where(
                CatalogEntryRecord.patch_id == candidate.patch_id
            )
            res = await db.execute(existing_query)
            existing = res.scalar_one_or_none()
            if existing:
                raise DuplicateCatalogEntryError(
                    f"Patch '{candidate.patch_id}' is already registered in catalog with ID '{existing.catalog_id}'."
                )

            sess_res = await db.execute(
                select(SessionRecord).where(SessionRecord.session_id == candidate.session_id)
            )
            session = sess_res.scalar_one_or_none()
            if not session:
                raise ValueError(
                    f"Session '{candidate.session_id}' not found. Cannot register unverified transformation."
                )

            lineage_query = (
                select(LineageStepRecord)
                .where(LineageStepRecord.session_id == candidate.session_id)
                .order_by(LineageStepRecord.timestamp.asc())
            )
            lin_res = await db.execute(lineage_query)
            steps = lin_res.scalars().all()

            patch_name = "verified_transformation"
            target_layer = "unknown_layer"
            transform_category = "DIRECT_WSP"
            math_definition: Dict[str, Any] = {}
            baseline_score = 0.5
            candidate_score = 0.5
            regression_matrix: Dict[str, Any] = {}

            backup = self.rollback_mgr._patch_backups.get(candidate.patch_id)
            if backup:
                _, backup_layer, backup_tensor, _ = backup
                target_layer = backup_layer
                math_definition["tensor_shape"] = list(backup_tensor.shape)

            for step in steps:
                args = step.tool_arguments or {}
                summary = step.output_summary or {}

                if step.action == "apply_patch" or "patch_id" in args:
                    if args.get("patch_id") == candidate.patch_id or summary.get("patch_id") == candidate.patch_id:
                        patch_name = args.get("patch_name", patch_name)
                        target_layer = args.get("target_layer", target_layer)
                        transform_category = summary.get("category", args.get("transform_type", transform_category))
                        math_definition.update({
                            "operation": args.get("operation"),
                            "rank": args.get("rank"),
                            "indices_count": len(args.get("indices", [])) if args.get("indices") else 0,
                            "delta_norm": summary.get("delta_norm"),
                            "baseline_hash": summary.get("baseline_hash"),
                            "patched_hash": summary.get("patched_hash"),
                        })

                if step.action == "run_benchmark" or "benchmark_suite" in args:
                    if args.get("patch_id") == candidate.patch_id or summary.get("patch_id") == candidate.patch_id:
                        candidate_score = summary.get("candidate_score", candidate_score)
                        controls = summary.get("controls", {})
                        baseline_score = controls.get("unmodified_baseline", baseline_score)
                        regression_matrix = {
                            "suite": args.get("benchmark_suite"),
                            "split": args.get("split"),
                            "candidate_score": candidate_score,
                            "controls": controls,
                            "delta_vs_baseline": summary.get("delta_vs_baseline", 0.0),
                            "regression_detected": summary.get("regression_detected", False),
                            "exposure_count": summary.get("exposure_count", 1),
                        }

            if not regression_matrix:
                raise ValueError(
                    f"Patch '{candidate.patch_id}' has not been evaluated in benchmark harness. Missing regression matrix."
                )

            if regression_matrix.get("regression_detected", False) is True:
                raise ValueError(
                    f"Patch '{candidate.patch_id}' failed regression controls (regression_detected is True)."
                )

            unmodified_baseline = regression_matrix.get("controls", {}).get("unmodified_baseline", baseline_score)
            if candidate_score < unmodified_baseline:
                raise ValueError(
                    f"Patch '{candidate.patch_id}' failed regression gate: candidate score {candidate_score} is lower than baseline {unmodified_baseline}."
                )

            delta_vs_baseline = round(candidate_score - baseline_score, 4)
            catalog_id = f"cat-{uuid.uuid4().hex[:8]}"
            now_dt = datetime.datetime.now(datetime.timezone.utc)

            record = CatalogEntryRecord(
                catalog_id=catalog_id,
                patch_id=candidate.patch_id,
                session_id=candidate.session_id,
                patch_name=patch_name,
                target_layer=target_layer,
                hypothesis=candidate.hypothesis,
                transform_category=transform_category,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                delta_vs_baseline=delta_vs_baseline,
                regression_matrix=regression_matrix,
                mathematical_definition=math_definition,
                affected_tensors=[target_layer],
                reproduction_conditions=candidate.reproduction_conditions or {"seed": 42, "device": "local"},
                created_at=now_dt,
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)

            return CatalogRecord(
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
                regression_matrix=record.regression_matrix or {},
                mathematical_definition=record.mathematical_definition or {},
                affected_tensors=record.affected_tensors or [],
                reproduction_conditions=record.reproduction_conditions or {},
                created_at=record.created_at.isoformat() if record.created_at else now_dt.isoformat(),
            )

    async def search_entries(
        self,
        query: Optional[str] = None,
        target_layer: Optional[str] = None,
        limit: int = 20,
    ) -> CatalogEntriesResponse:
        await self.ensure_db()
        async with async_session_factory() as db:
            stmt = select(CatalogEntryRecord)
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

            if filters:
                stmt = stmt.where(*filters)

            stmt = stmt.order_by(CatalogEntryRecord.created_at.desc()).limit(max(1, min(100, limit)))
            res = await db.execute(stmt)
            records = res.scalars().all()

            items = [
                CatalogEntryItem(
                    catalog_id=r.catalog_id,
                    patch_name=r.patch_name,
                    target_layer=r.target_layer,
                    hypothesis=r.hypothesis,
                    transform_category=r.transform_category,
                    baseline_score=r.baseline_score or 0.0,
                    candidate_score=r.candidate_score or 0.0,
                    created_at=r.created_at.isoformat() if r.created_at else "",
                )
                for r in records
            ]

            return CatalogEntriesResponse(total=len(items), entries=items)

    async def get_entry_by_id(self, catalog_id: str) -> Optional[CatalogRecord]:
        await self.ensure_db()
        async with async_session_factory() as db:
            stmt = select(CatalogEntryRecord).where(CatalogEntryRecord.catalog_id == catalog_id)
            res = await db.execute(stmt)
            r = res.scalar_one_or_none()
            if not r:
                return None
            return CatalogRecord(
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
                regression_matrix=r.regression_matrix or {},
                mathematical_definition=r.mathematical_definition or {},
                affected_tensors=r.affected_tensors or [],
                reproduction_conditions=r.reproduction_conditions or {},
                created_at=r.created_at.isoformat() if r.created_at else "",
            )


_default_catalog_service: Optional[CatalogService] = None


def get_catalog_service() -> CatalogService:
    global _default_catalog_service
    if _default_catalog_service is None:
        _default_catalog_service = CatalogService()
    return _default_catalog_service
