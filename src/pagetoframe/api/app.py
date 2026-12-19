"""Review service with optional local or remote inference."""

import base64
import logging
import math
import sysconfig
from collections.abc import Callable
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated

import av
import pymupdf
from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from pagetoframe.api.examples import Example, example_review, guide_pdf
from pagetoframe.api.schemas import EvidenceResponse, Review
from pagetoframe.documents.pdf import read_pdf_pages
from pagetoframe.documents.reader import render_pages
from pagetoframe.media.decode import clip_duration
from pagetoframe.verification.pipeline import VerificationPipeline
from pagetoframe.verification.query import UnsupportedQuestion, parse_question
from pagetoframe.verification.runtime import load_pipeline, run_verification

MIB = 1024 * 1024
GUIDE_LIMIT, VIDEO_LIMIT = 8 * MIB, 64 * MIB
LOG = logging.getLogger(__name__)


def _web_dir() -> Path:
    checkout = Path(__file__).resolve().parents[3] / "web"
    if (checkout / "index.html").is_file():
        return checkout
    return Path(sysconfig.get_path("data")) / "share/pagetoframe/web"


def _save(upload: UploadFile, path: Path, limit: int) -> None:
    size = 0
    with path.open("wb") as f:
        while chunk := upload.file.read(MIB):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"{path.suffix} exceeds {limit // MIB} MiB.")
            if size == len(chunk):
                valid = (
                    chunk.startswith(b"%PDF-") if path.suffix == ".pdf" else chunk[4:8] == b"ftyp"
                )
                if not valid:
                    raise HTTPException(415, f"Expected a {path.suffix} file.")
            f.write(chunk)
    if not size:
        raise HTTPException(422, "Both files must contain data.")


def _check_inputs(guide: Path, clip: Path) -> int:
    try:
        count = len(read_pdf_pages(guide))
    except (ValueError, RuntimeError, pymupdf.FileDataError) as exc:
        raise HTTPException(422, "Use an unlocked PDF with one to three pages.") from exc
    try:
        with av.open(str(clip), format="mp4") as video:
            stream = video.streams.video[0]
            if stream.codec_context.name != "h264":
                raise HTTPException(415, "Use an MP4 with H.264 video for browser playback.")
            if (
                max(stream.width, stream.height) > 1920
                or stream.width * stream.height > 1920 * 1080
            ):
                raise HTTPException(422, "Use a video up to 1080p.")
            next(video.decode(stream))
        duration = clip_duration(clip)
        if not math.isfinite(duration) or not 0 < duration <= 120:
            raise HTTPException(422, "Use a clip up to 120 seconds long.")
    except (OSError, ValueError, IndexError, StopIteration, av.FFmpegError) as exc:
        raise HTTPException(422, "Could not read this video.") from exc
    return count


def _response(review: Review, guide: Path, page_count: int) -> EvidenceResponse:
    page_id = review.requirement.page_id
    preview = None
    if page_id:
        buffer = BytesIO()
        render_pages(guide)[page_id].save(buffer, format="PNG")
        preview = base64.b64encode(buffer.getvalue()).decode("ascii")
    return EvidenceResponse(review=review, page_count=page_count, page_png_base64=preview)


def _examples():
    examples = {}
    with TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "packing-guide.pdf"
        for key in ("blue", "orange", "unspecified"):
            data = guide_pdf(key)
            pdf.write_bytes(data)
            examples[key] = (_response(example_review(key, pdf), pdf, 2), data)
    return examples


def create_app(
    loader: Callable[[], VerificationPipeline] | None = None,
    *,
    remote_verify: Callable[[Path, Path, str], dict] | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    if loader is not None and remote_verify is not None:
        raise ValueError("Choose one inference backend.")
    web = web_dir or _web_dir()
    busy = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.examples = _examples()
        app.state.pipeline = loader() if loader is not None else None
        try:
            yield
        finally:
            app.state.pipeline = None

    app = FastAPI(title="PageToFrame", lifespan=lifespan)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            if request.headers.get("sec-fetch-site") in {"same-site", "cross-site"}:
                return JSONResponse(
                    {"detail": "Submit files from the PageToFrame review page."}, status_code=403
                )
            if loader is None and remote_verify is None:
                return JSONResponse({"detail": "Live inference is disabled."}, status_code=503)
            length = request.headers.get("content-length", "")
            if (
                not length.isascii()
                or not length.isdigit()
                or len(length) > 12
                or "transfer-encoding" in request.headers
            ):
                return JSONResponse({"detail": "Provide a content length."}, status_code=411)
            if int(length) > GUIDE_LIMIT + VIDEO_LIMIT + MIB:
                return JSONResponse({"detail": "Upload exceeds the limit."}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        enabled = remote_verify is not None or app.state.pipeline is not None
        return {"mode": "inference" if enabled else "example"}

    @app.get("/api/examples/{key}/guide.pdf")
    def example_pdf(key: Example):
        return Response(app.state.examples[key][1], media_type="application/pdf")

    @app.get("/api/examples/{key}")
    def example(key: Example) -> EvidenceResponse:
        return app.state.examples[key][0]

    @app.post("/api/verify")
    def verify(
        guide: UploadFile,
        video: UploadFile,
        question: Annotated[str, Form(min_length=1, max_length=240)],
    ) -> EvidenceResponse:
        question = question.strip()
        try:
            parse_question(question)
        except UnsupportedQuestion as exc:
            raise HTTPException(422, str(exc)) from exc
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "The model is busy. Retry when the current check finishes.")
        try:
            with TemporaryDirectory(prefix="pagetoframe-") as tmp:
                pdf, clip = Path(tmp) / "guide.pdf", Path(tmp) / "clip.mp4"
                _save(guide, pdf, GUIDE_LIMIT)
                _save(video, clip, VIDEO_LIMIT)
                count = _check_inputs(pdf, clip)
                try:
                    if remote_verify is None:
                        data = run_verification(app.state.pipeline, pdf, clip, question)
                    else:
                        data = remote_verify(pdf, clip, question)
                    review = Review(source="inference", question=question, **data)
                    return _response(review, pdf, count)
                except (ValueError, av.FFmpegError) as exc:
                    raise HTTPException(422, "Could not verify these inputs.") from exc
                except RuntimeError as exc:
                    LOG.exception("Verification failed")
                    raise HTTPException(503, "Inference failed. Check the server logs.") from exc
        finally:
            busy.release()

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(web / "index.html")

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str):
        if name not in {"app.css", "app.js", "parcel.mp4"}:
            raise HTTPException(404)
        return FileResponse(web / name)

    return app


def live() -> FastAPI:
    def load():
        pipeline, _ = load_pipeline(color=True, retrieval=True, cache_dir=None, detector_batch=2)
        return pipeline

    return create_app(load)


app = create_app()
