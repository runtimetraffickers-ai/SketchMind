import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/health")
@app.get("/api/categories")
@app.post("/api/predict")
@app.post("/api/generate")
@app.post("/api/reconstruct")
@app.post("/api/variations")
@app.post("/api/interpolate")
async def call_inference(request: Request):
    base_url = os.getenv("API_URL")
    if not base_url:
        raise HTTPException(503, "Missing inference binding. Start with vercel dev.")

    path = request.scope["route"].path
    url = base_url.rstrip("/") + path
    headers = {"content-type": request.headers.get("content-type", "application/json")}

    try:
        async with httpx.AsyncClient(timeout=45) as client:
            result = await client.request(
                request.method, url, content=await request.body(), headers=headers
            )
    except httpx.TimeoutException:
        raise HTTPException(504, "Inference timed out.")
    except httpx.RequestError:
        raise HTTPException(502, "Cannot reach inference service.")

    return Response(
        content=result.content,
        status_code=result.status_code,
        media_type=result.headers.get("content-type", "application/json"),
        headers={"Cache-Control": "no-store"},
    )

public = Path(__file__).resolve().parent / "public"

if not os.getenv("VERCEL") and public.is_dir():
    app.mount("/", StaticFiles(directory=public, html=True))
