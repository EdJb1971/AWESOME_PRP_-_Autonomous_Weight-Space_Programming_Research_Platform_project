from fastapi import APIRouter, Depends, Query

from backend.src.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogRecord,
    CatalogRegistrationRequest,
    CatalogRegistrationResponse,
)
from backend.src.catalog.catalog_service import get_catalog_service
from backend.src.core.auth import require_token
from backend.src.core.errors import ERROR_RESPONSES, Invalid, NotFound

router = APIRouter(
    prefix="/api/v1/catalog",
    tags=["Transformation Catalog"],
    dependencies=[Depends(require_token)],
    responses=ERROR_RESPONSES,
)


@router.get("/entries", response_model=CatalogEntriesResponse)
async def list_catalog_entries(
    query: str | None = Query(None, description="Keyword search across hypothesis and layer"),
    target_layer: str | None = Query(None, description="Target parameter tensor name"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results to return"),
):
    service = get_catalog_service()
    return await service.search_entries(query=query, target_layer=target_layer, limit=limit)


@router.post("/register", response_model=CatalogRegistrationResponse)
async def register_catalog_entry(req: CatalogRegistrationRequest):
    if not req.patch_id or not req.session_id or (not req.hypothesis):
        raise Invalid("Fields patch_id, session_id, and hypothesis are mandatory.")
    service = get_catalog_service()
    record = await service.register_patch(req)
    return CatalogRegistrationResponse(catalog_id=record.catalog_id, registered_at=record.created_at, status="indexed")


@router.get("/entries/{catalog_id}", response_model=CatalogRecord)
async def get_catalog_entry_detail(catalog_id: str):
    service = get_catalog_service()
    record = await service.get_entry_by_id(catalog_id)
    if not record:
        raise NotFound(f"Catalog entry '{catalog_id}' not found")
    return record
