"""HTTP API + single-file web UI: say a word, get an image.

Endpoints
---------
GET  /                        the UI
GET  /health                  liveness + model info
GET  /api/classes             the ten words the model knows (+ synonyms)
POST /api/generate            {"prompt","n","steps","guidance","seed"} -> images
GET  /api/stream              same, as Server-Sent Events (live denoising frames)
POST /v1/images/generations   OpenAI-compatible image endpoint
GET  /images/{id}.png         PNG bytes for a generated image
"""
from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import EngineArgs
from .data import CLASSES
from .engine import ClientGone, DiffusionEngine, EngineBusy, GenerationResult
from .text import classes_payload, resolve

_WEB_DIR = Path(__file__).resolve().parent / "web"


# --------------------------------------------------------------------------- models

class GenerateRequest(BaseModel):
    prompt: str = Field(..., examples=["a cat"])
    n: int = 1
    steps: Optional[int] = None
    guidance: Optional[float] = None
    seed: Optional[int] = None
    upscale: Optional[Literal["nearest", "bilinear"]] = None


class ImagesRequest(BaseModel):
    """Shape of OpenAI's ``POST /v1/images/generations`` (the useful subset)."""

    prompt: str
    n: int = 1
    size: str = "256x256"
    response_format: Literal["b64_json", "url"] = "b64_json"
    steps: Optional[int] = None
    guidance: Optional[float] = None
    seed: Optional[int] = None
    user: Optional[str] = None


# --------------------------------------------------------------------------- image store

class ImageStore:
    """Generated PNGs, kept in memory just long enough to be fetched by URL."""

    def __init__(self, max_images: int = 256):
        self.max_images = max_images
        self._data: OrderedDict[str, bytes] = OrderedDict()

    def put(self, image_id: str, png: bytes) -> None:
        self._data[image_id] = png
        self._data.move_to_end(image_id)
        while len(self._data) > self.max_images:
            self._data.popitem(last=False)

    def get(self, image_id: str) -> bytes | None:
        png = self._data.get(image_id)
        if png is not None:
            self._data.move_to_end(image_id)
        return png

    def __len__(self) -> int:
        return len(self._data)


def _b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


def _result_payload(res: GenerationResult, include_b64: bool = True) -> dict[str, Any]:
    return {
        "prompt": res.prompt,
        "class": res.class_name,
        "class_id": res.class_id,
        "match": res.match,
        "steps": res.steps,
        "guidance": res.guidance,
        "seed": res.seed,
        "seconds": round(res.seconds, 3),
        "upscale": res.upscale,
        "images": [
            {
                "id": im.image_id,
                "url": f"/images/{im.image_id}.png",
                **({"b64": _b64(im.png)} if include_b64 else {}),
                "seed": im.seed,
                "class": im.class_name,
            }
            for im in res.images
        ],
    }


# --------------------------------------------------------------------------- app

def create_app(args: EngineArgs) -> FastAPI:
    engine = DiffusionEngine(args)
    store = ImageStore()
    app = FastAPI(title="micro-diffusion", version="0.1.0", description=__doc__)
    app.state.engine = engine
    app.state.store = store

    @app.on_event("startup")
    async def _startup() -> None:
        engine.load()

    # ------------------------------------------------------------------ UI
    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(_WEB_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    async def health():
        info = engine.describe()
        return {"status": "ok" if engine.ready else "loading", **info, "cached_images": len(store)}

    @app.get("/api/classes")
    async def classes():
        return {
            "model": args.served_model_name,
            "defaults": {"steps": args.default_steps, "guidance": args.default_guidance, "n": 1},
            "max_n": args.max_batch,
            "scale": args.scale,
            "upscale": args.upscale,
            "classes": classes_payload(),
        }

    @app.get("/images/{image_id}.png")
    async def image(image_id: str):
        png = store.get(image_id)
        if png is None:
            raise HTTPException(status_code=404, detail="image not found (cache is in memory)")
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})

    # ------------------------------------------------------------------ JSON generate
    @app.post("/api/generate")
    async def generate(req: GenerateRequest):
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: engine.generate(
                    req.prompt, n=req.n, steps=req.steps, guidance=req.guidance, seed=req.seed,
                    emit_frames=False, upscale=req.upscale,
                ),
            )
        except EngineBusy as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        for im in res.images:
            store.put(im.image_id, im.png)
        return JSONResponse(_result_payload(res))

    # ------------------------------------------------------------------ SSE generate
    @app.get("/api/stream")
    async def stream(
        prompt: str = Query(..., examples=["a cat"]),
        n: int = 1,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        seed: Optional[int] = None,
        upscale: Optional[Literal["nearest", "bilinear"]] = None,
    ):
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple] = asyncio.Queue(maxsize=64)
        cancelled = threading.Event()

        def push(item: tuple) -> None:
            """Hand ``item`` to the event loop; drop frames for a stalled client."""
            def put() -> None:
                if queue.full():
                    return
                queue.put_nowait(item)
            try:
                loop.call_soon_threadsafe(put)
            except RuntimeError:  # loop closed while the worker was still running
                cancelled.set()

        class_id, class_name, match = resolve(prompt)

        def work() -> None:
            try:
                res = engine.generate(
                    prompt, n=n, steps=steps, guidance=guidance, seed=seed,
                    on_frame=lambda i, total, png: push(("frame", i, total, _b64(png))),
                    should_stop=cancelled.is_set,
                    upscale=upscale,
                )
                push(("done", res))
            except ClientGone:
                print("stream: client left, generation aborted", flush=True)
            except EngineBusy as exc:
                push(("error", str(exc)))
            except Exception as exc:  # surface the error in the browser, don't hang the SSE
                push(("error", f"{type(exc).__name__}: {exc}"))

        def sse(obj: dict) -> str:
            return f"data: {json.dumps(obj)}\n\n"

        async def events():
            yield sse({"event": "start", "prompt": prompt, "class": class_name,
                       "class_id": class_id, "match": match, "n": max(1, min(int(n), args.max_batch))})
            worker = loop.run_in_executor(None, work)
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=10)
                    except asyncio.TimeoutError:
                        # keep the connection warm through proxies while the GPU works
                        yield ": ping\n\n"
                        continue
                    if item[0] == "frame":
                        _, i, total, b64 = item
                        yield sse({"event": "frame", "i": i, "total": total,
                                   "image": f"data:image/png;base64,{b64}"})
                    elif item[0] == "done":
                        res: GenerationResult = item[1]
                        for im in res.images:
                            store.put(im.image_id, im.png)
                        yield sse({"event": "done", **_result_payload(res, include_b64=False)})
                        break
                    else:
                        yield sse({"event": "error", "message": item[1]})
                        break
            finally:
                # the client may have gone away: tell the worker to stop early
                cancelled.set()
                worker.cancel()
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    # ------------------------------------------------------------------ OpenAI-compatible
    @app.post("/v1/images/generations")
    async def images_generations(req: ImagesRequest):
        loop = asyncio.get_running_loop()
        t0 = time.time()
        try:
            res = await loop.run_in_executor(
                None,
                lambda: engine.generate(
                    req.prompt, n=req.n, steps=req.steps, guidance=req.guidance, seed=req.seed,
                    emit_frames=False,
                ),
            )
        except EngineBusy as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        data = []
        for im in res.images:
            store.put(im.image_id, im.png)
            entry: dict[str, Any] = {"revised_prompt": f"{res.class_name}"}
            if req.response_format == "url":
                entry["url"] = f"/images/{im.image_id}.png"
            entry["b64_json"] = _b64(im.png)
            data.append(entry)
        return JSONResponse({
            "created": int(t0),
            "data": data,
            "model": args.served_model_name,
            "meta": {"class": res.class_name, "match": res.match, "steps": res.steps,
                     "guidance": res.guidance, "seconds": round(res.seconds, 3)},
        })

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{
                "id": args.served_model_name, "object": "model", "created": int(time.time()),
                "owned_by": "micro-diffusion", "classes": CLASSES,
            }],
        }

    return app


def run_server(args: EngineArgs) -> None:
    app = create_app(args)
    print(f"micro-diffusion listening on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
