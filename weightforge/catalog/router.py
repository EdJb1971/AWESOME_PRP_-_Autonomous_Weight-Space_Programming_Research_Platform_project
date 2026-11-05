import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from weightforge.catalog.catalog_models import (
    CatalogEntriesResponse,
    CatalogRecord,
    CatalogRegistrationRequest,
    CatalogReplayReport,
    CatalogReplayRequest,
    ExperimentArchiveExportRequest,
    ExperimentArchiveSummary,
)
from weightforge.catalog.catalog_service import get_catalog_service
from weightforge.config import get_settings
from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, Invalid, NotFound, StateIntegrityError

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
    offset: int = Query(0, ge=0, description="Pagination offset"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results to return"),
):
    service = get_catalog_service()
    return await service.search_entries(query=query, target_layer=target_layer, offset=offset, limit=limit)


@router.post("/register", response_model=CatalogRecord)
async def register_catalog_entry(req: CatalogRegistrationRequest):
    if not req.regression_id and (not req.patch_id or not req.session_id or not req.hypothesis):
        raise Invalid("Provide regression_id, or legacy patch_id, session_id, and hypothesis.")
    service = get_catalog_service()
    return await service.register_patch(req)


@router.get("/entries/{catalog_id}", response_model=CatalogRecord)
async def get_catalog_entry_detail(catalog_id: str):
    service = get_catalog_service()
    record = await service.get_entry_by_id(catalog_id)
    if not record:
        raise NotFound(f"Catalog entry '{catalog_id}' not found")
    return record


@router.get(
    "/entries/{catalog_id}/export",
    openapi_extra={
        "responses": {
            "200": {
                "description": "Portable .wfpatch zip artifact",
                "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
            }
        }
    },
)
async def export_catalog_entry(catalog_id: str):
    data = await get_catalog_service().export_wfpatch_bytes(catalog_id)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{catalog_id}.wfpatch"'},
    )


@router.post(
    "/import",
    response_model=CatalogRecord,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def import_catalog_entry(
    request: Request,
    target_model_id: str | None = Query(None, min_length=1, max_length=128),
):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() not in {
        "application/zip",
        "application/octet-stream",
    }:
        raise Invalid("Upload .wfpatch archive with Content-Type application/zip or application/octet-stream")
    settings = get_settings()
    settings.ensure_dirs()
    descriptor, filename = tempfile.mkstemp(prefix=".wfpatch-", dir=settings.data_dir)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            async for chunk in request.stream():
                await run_in_threadpool(stream.write, chunk)
            await run_in_threadpool(stream.flush)
        return await get_catalog_service().import_wfpatch_file(temporary, target_model_id=target_model_id)
    except ClientDisconnect as exc:
        raise Invalid("Upload disconnected before completion") from exc
    except OSError as exc:
        raise StateIntegrityError("Unable to store uploaded .wfpatch archive") from exc
    finally:
        temporary.unlink(missing_ok=True)


@router.post("/entries/{catalog_id}/replay", response_model=CatalogReplayReport)
async def replay_catalog_entry(catalog_id: str, req: CatalogReplayRequest):
    return await get_catalog_service().replay_entry(catalog_id, req)


@router.post(
    "/archives/export",
    openapi_extra={
        "responses": {
            "200": {
                "description": "Portable experiment archive zip (unverified)",
                "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
            }
        }
    },
)
async def export_experiment_archive(req: ExperimentArchiveExportRequest):
    data = await get_catalog_service().export_experiment_archive_bytes(req)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{req.session_id}.wfarchive.zip"'},
    )


@router.post(
    "/archives/import",
    response_model=ExperimentArchiveSummary,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def import_experiment_archive(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() not in {
        "application/zip",
        "application/octet-stream",
    }:
        raise Invalid("Upload experiment archive with Content-Type application/zip or application/octet-stream")
    settings = get_settings()
    settings.ensure_dirs()
    descriptor, filename = tempfile.mkstemp(prefix=".wfarch-", dir=settings.data_dir)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            async for chunk in request.stream():
                await run_in_threadpool(stream.write, chunk)
            await run_in_threadpool(stream.flush)
        return await get_catalog_service().import_experiment_archive_file(temporary)
    except ClientDisconnect as exc:
        raise Invalid("Upload disconnected before completion") from exc
    except OSError as exc:
        raise StateIntegrityError("Unable to store uploaded experiment archive") from exc
    finally:
        temporary.unlink(missing_ok=True)


@router.get("/archives/{archive_id}")
def get_experiment_archive_detail(archive_id: str):
    return get_catalog_service().get_experiment_archive(archive_id)
