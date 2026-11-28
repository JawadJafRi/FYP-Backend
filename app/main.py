"""AERONAV workstation service — FastAPI application.

Run (from D:/FYP/backend):   .venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
API docs while running:      http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from . import db, jobs
from .api import maps, media, simulations, system
from .config import APP_NAME, ROOT, VERSION

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

FRONTEND_DIST = ROOT.parent / "Web Frontend" / "dist"


@asynccontextmanager
async def lifespan(app):
    db.connect()
    jobs.start()
    yield


app = FastAPI(title=APP_NAME, version=VERSION, lifespan=lifespan,
              description="Backend of the GPS-denied vision-based map-following drone project (modules M1–M5).")

app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                                                  "http://localhost:4173", "http://127.0.0.1:4173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Pydantic errors as one readable message (plus the raw list)."""
    errors = exc.errors()
    first = errors[0] if errors else {}
    field = ".".join(str(p) for p in first.get("loc", []) if p not in ("body", "query"))
    message = f"{field}: {first.get('msg', 'invalid value')}" if field else first.get("msg", "Invalid request.")
    safe = [{k: v for k, v in e.items() if k != "ctx"} for e in errors]
    return JSONResponse(status_code=422, content={"detail": {"message": message, "errors": jsonable_encoder(safe)}})


for r in (system.router, maps.router, media.router, simulations.router):
    app.include_router(r)


# Serve the built front-end (npm run build) from the same port when it exists.
if FRONTEND_DIST.exists():
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse(status_code=404, content={"detail": "Not found."})
        target = (FRONTEND_DIST / path).resolve()
        if path and target.is_file() and Path(FRONTEND_DIST.resolve()) in target.parents:
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
