import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from weightforge.core.auth import require_token
from weightforge.core.errors import ERROR_RESPONSES, Invalid, NotFound, StateIntegrityError
from weightforge.datasets.registry import dataset_root, get_dataset_registry
from weightforge.datasets.schemas import DatasetExamples, DatasetImportResult, DatasetInfo, DatasetList, Split
from weightforge.datasets.starters import StarterInfo, starter_bytes, starter_catalog

router = APIRouter(
    prefix="/api/v1/datasets", tags=["Datasets"], dependencies=[Depends(require_token)], responses=ERROR_RESPONSES
)


@router.post(
    "/import",
    response_model=DatasetImportResult,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/x-ndjson": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def import_dataset(request: Request, name: str = Query(..., min_length=1, max_length=120)):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/x-ndjson":
        raise Invalid("Upload JSONL with Content-Type application/x-ndjson")
    root = dataset_root()
    root.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix=".upload-", dir=root)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            async for chunk in request.stream():
                await run_in_threadpool(stream.write, chunk)
            await run_in_threadpool(stream.flush)
        return await run_in_threadpool(get_dataset_registry().import_file, temporary, name)
    except ClientDisconnect as exc:
        raise Invalid("Dataset upload disconnected before completion") from exc
    except OSError as exc:
        raise StateIntegrityError("Unable to store dataset upload") from exc
    finally:
        temporary.unlink(missing_ok=True)


@router.get("", response_model=DatasetList)
def list_datasets(offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
    return get_dataset_registry().list(offset, limit)


@router.get("/starters", response_model=list[StarterInfo])
def list_starters():
    return starter_catalog()


@router.post("/starters/{key}", response_model=DatasetImportResult)
def import_starter(key: str):
    catalog = {item.key: item for item in starter_catalog()}
    if key not in catalog:
        raise NotFound("Starter dataset not found")
    root = dataset_root()
    root.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix=".upload-", dir=root)
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(starter_bytes(key))
        return get_dataset_registry().import_file(temporary, catalog[key].name)
    finally:
        temporary.unlink(missing_ok=True)


@router.get("/{dataset_id}", response_model=DatasetInfo)
def dataset_info(dataset_id: str):
    return get_dataset_registry().read_verified(dataset_id)[0]


@router.get("/{dataset_id}/examples", response_model=DatasetExamples)
def dataset_examples(
    dataset_id: str, split: Split = "dev", offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)
):
    return get_dataset_registry().examples(dataset_id, split, offset, limit)
