from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from weightforge.activations.router import router as activations_router
from weightforge.benchmarks.router import router as benchmarks_router
from weightforge.catalog.router import router as catalog_router
from weightforge.config import get_settings
from weightforge.core.auth import get_auth_token
from weightforge.core.errors import DomainError, domain_error_handler, request_validation_handler
from weightforge.core.http import RequestMiddleware, configure_logging, logger
from weightforge.datasets.router import router as datasets_router
from weightforge.evaluation.router import router as evaluation_router
from weightforge.inspection.router import router as inspection_router
from weightforge.orchestrator.router import router as orchestrator_router
from weightforge.runtime.router import router as runtime_router
from weightforge.transforms.router import router as transforms_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch

    torch.use_deterministic_algorithms(True)
    handler = configure_logging()
    # Local startup console only; never place credentials in structured request logs.
    try:
        print(f"WeightForge bearer token: {get_auth_token()}", flush=True)
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


app = FastAPI(
    title="WeightForge Engine",
    description="Experimental Weight-Space Programming Platform Backend",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(DomainError, domain_error_handler)
app.add_exception_handler(RequestValidationError, request_validation_handler)
app.add_middleware(RequestMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

app.include_router(inspection_router)
app.include_router(activations_router)
app.include_router(transforms_router)
app.include_router(benchmarks_router)
app.include_router(orchestrator_router)
app.include_router(catalog_router)
app.include_router(runtime_router)
app.include_router(datasets_router)
app.include_router(evaluation_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "WeightForge Engine"}
