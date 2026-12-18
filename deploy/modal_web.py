import base64
import hmac
import os
from pathlib import Path

import modal

from deploy.modal_gpu import app, base, make_review_app

WEB = Path("/opt/pagetoframe/web")
web_image = base.pip_install(
    "fastapi==0.168.3", "pydantic==2.14.4", "python-multipart==0.0.36"
).add_local_python_source("pagetoframe")
for asset in ("app.css", "app.js", "index.html", "parcel.mp4"):
    web_image = web_image.add_local_file(
        Path(__file__).resolve().parents[1] / "web" / asset, WEB.as_posix() + "/" + asset
    )


def protected_app(password: str, *, web_dir: Path = WEB):
    from fastapi import Response

    if len(password) < 24 or not password.isascii() or not password.isprintable():
        raise ValueError("Use at least 24 printable ASCII characters for the review password.")
    expected = b"Basic " + base64.b64encode(f"reviewer:{password}".encode("ascii"))
    service = make_review_app(web_dir=web_dir)

    @service.middleware("http")
    async def authenticate(request, call_next):
        supplied = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(supplied, expected):
            return Response(
                status_code=401,
                headers={
                    "WWW-Authenticate": 'Basic realm="PageToFrame"',
                    "Cache-Control": "no-store",
                },
            )
        return await call_next(request)

    return service


@app.function(
    image=web_image,
    secrets=[modal.Secret.from_name("pagetoframe-review", required_keys=["PAGETOFRAME_PASSWORD"])],
    min_containers=0,
    max_containers=1,
    timeout=600,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    return protected_app(os.environ["PAGETOFRAME_PASSWORD"])
