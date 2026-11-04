import logging
import os
import secrets
from typing import Optional
from fastapi import APIRouter, HTTPException, Header, Query, status
from backend.src.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogRecord,
    CatalogRegistrationRequest,
    CatalogRegistrationResponse,
    DuplicateCatalogEntryError,
)
from backend.src.catalog.catalog_service import get_catalog_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/catalog", tags=["Transformation Catalog"])

DEFAULT_LOCAL_SECRET = "valid-secret-key"


def verify_bearer_token(authorization: Optional[str] = Header(None)) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header. Bearer token required.",
        )
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
        )
    token = authorization[len("Bearer "):].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Empty bearer token provided.",
        )
    configured_secret = os.environ.get("LOCAL_SECRET_TOKEN", DEFAULT_LOCAL_SECRET)
    if not secrets.compare_digest(token, configured_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )
    return token


@router.get("/entries", response_model=CatalogEntriesResponse)
async def list_catalog_entries(
    query: Optional[str] = Query(None, description="Keyword search across hypothesis and layer"),
    target_layer: Optional[str] = Query(None, description="Target parameter tensor name"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results to return"),
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    service = get_catalog_service()
    try:
        return await service.search_entries(query=query, target_layer=target_layer, limit=limit)
    except Exception as exc:
        logger.error("Catalog search failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@router.post("/register", response_model=CatalogRegistrationResponse)
async def register_catalog_entry(
    req: CatalogRegistrationRequest,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    if not req.patch_id or not req.session_id or not req.hypothesis:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Fields patch_id, session_id, and hypothesis are mandatory.",
        )
    service = get_catalog_service()
    try:
        record = await service.register_patch(req)
        return CatalogRegistrationResponse(
            catalog_id=record.catalog_id,
            registered_at=record.created_at,
            status="indexed",
        )
    except DuplicateCatalogEntryError as exc:
        logger.warning("Catalog registration conflict: %s", exc)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except ValueError as exc:
        logger.warning("Catalog registration validation error: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Catalog registration error: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.get("/entries/{catalog_id}", response_model=CatalogRecord)
async def get_catalog_entry_detail(
    catalog_id: str,
    authorization: Optional[str] = Header(None),
):
    verify_bearer_token(authorization)
    service = get_catalog_service()
    record = await service.get_entry_by_id(catalog_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Catalog entry '{catalog_id}' not found")
    return record
