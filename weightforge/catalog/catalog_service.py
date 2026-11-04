"""Read legacy catalog metadata without claiming it is verified research."""

from typing import NoReturn

from sqlalchemy import or_, select

from weightforge.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogEntryItem,
    CatalogEntryRecord,
    CatalogRecord,
    CatalogRegistrationRequest,
)
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import init_db, new_session


class CatalogService:
    def __init__(self):
        self._initialized = False

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    async def register_patch(self, candidate: CatalogRegistrationRequest) -> NoReturn:
        raise FeatureUnavailable(
            "Catalog registration is unavailable until real evaluation and reproducible artifacts ship in Phases 3–4. Existing entries are unverified legacy metadata."
        )

    async def search_entries(
        self,
        query: str | None = None,
        target_layer: str | None = None,
        limit: int = 20,
    ) -> CatalogEntriesResponse:
        await self.ensure_db()
        async with new_session() as db:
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

    async def get_entry_by_id(self, catalog_id: str) -> CatalogRecord | None:
        await self.ensure_db()
        async with new_session() as db:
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


@singleton
def get_catalog_service() -> CatalogService:
    return CatalogService()
