from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.src.activations.router import router as activations_router
from backend.src.benchmarks.router import router as benchmarks_router
from backend.src.catalog.router import router as catalog_router
from backend.src.inspection.router import router as inspection_router
from backend.src.orchestrator.router import router as orchestrator_router
from backend.src.transforms.router import router as transforms_router

app = FastAPI(
    title="WeightForge Engine",
    description="Experimental Weight-Space Programming Platform Backend",
    version="1.0.0",
)

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(inspection_router)
app.include_router(activations_router)
app.include_router(transforms_router)
app.include_router(benchmarks_router)
app.include_router(orchestrator_router)
app.include_router(catalog_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "WeightForge Engine"}
