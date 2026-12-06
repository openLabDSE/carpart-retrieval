"""Demo-only app: part-type identifier + demo page + /health. No YOLO, OCR, Qdrant or old endpoints."""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from .api.prototype import demo_page
from .api.prototype import router as prototype_router

app = FastAPI(title="Part-type demo", docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(prototype_router, prefix="/api/v1")
app.add_api_route("/demo", demo_page, methods=["GET"], response_class=HTMLResponse, include_in_schema=False)


@app.get("/health")
def health():
    return {"status": "healthy"}
