import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import modal

app = modal.App("pagetoframe")
weights = modal.Volume.from_name("pagetoframe-weights-v1", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==2.4.6", "Pillow==12.3.0", "PyMuPDF==1.28.2", "av==16.0.1"
)
hub = base.pip_install("huggingface-hub==0.36.2").env({"HF_HUB_CACHE": "/weights/hub"})
download_image = hub.add_local_python_source("pagetoframe")
gpu_image = (
    hub.pip_install(
        "torch==2.14.1",
        "torchvision==0.29.1",
        "transformers==4.57.3",
        "bitsandbytes==0.49.2",
        "accelerate==1.12.0",
        "peft==0.18.0",
        "sentencepiece>=0.2,<1",
        "scipy>=1.11,<2",
    )
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("pagetoframe")
)


@app.function(image=download_image, volumes={"/weights": weights}, timeout=1800, max_containers=1)
def cache_models() -> dict[str, str]:
    """Download on CPU and publish complete snapshots before requesting a GPU."""
    from huggingface_hub import snapshot_download

    from pagetoframe.models import detector, qwen, siglip

    revisions = {}
    for model in (qwen, detector, siglip):
        folder = Path(
            snapshot_download(
                repo_id=model.MODEL_ID,
                revision=model.REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
                max_workers=4,
            )
        )
        if (
            folder.name != model.REVISION
            or not (folder / "config.json").is_file()
            or not any(p.is_file() for p in folder.glob("*.safetensors"))
        ):
            raise RuntimeError(f"Incomplete snapshot for {model.MODEL_ID}")
        revisions[model.MODEL_ID] = model.REVISION
        print("Cached", model.MODEL_ID, model.REVISION[:12])
    weights.commit()
    return revisions


@app.cls(
    image=gpu_image,
    gpu="T4",
    volumes={"/weights": weights.with_mount_options(read_only=True)},
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    startup_timeout=900,
    timeout=600,
    retries=0,
)
class Verifier:
    @modal.enter()
    def load(self):
        import torch

        from pagetoframe.verification.runtime import load_pipeline, measure_cuda

        bundle, self.load_stats = measure_cuda(
            torch.cuda,
            lambda: load_pipeline(color=True, retrieval=True, cache_dir=None, detector_batch=2),
        )
        self.pipeline = bundle[0]
        self.device = torch.cuda.get_device_name(0)
        self.calls = 0

    @modal.method()
    def verify(self, guide: bytes, video: bytes, question: str) -> tuple[dict, dict]:
        import torch

        from pagetoframe.verification.runtime import measure_cuda, run_verification

        with TemporaryDirectory(prefix="pagetoframe-") as tmp:
            pdf, clip = Path(tmp) / "guide.pdf", Path(tmp) / "clip.mp4"
            pdf.write_bytes(guide)
            clip.write_bytes(video)
            data, stats = measure_cuda(
                torch.cuda, lambda: run_verification(self.pipeline, pdf, clip, question)
            )
        self.calls += 1
        return data, dict(gpu=self.device, load=self.load_stats, call=self.calls, **stats)


def make_review_app(*, stats: list | None = None, web_dir: Path | None = None):
    """Keep validation, previews and scripted examples on the API host."""
    from pagetoframe.api.app import create_app

    worker = Verifier()

    def invoke(pdf: Path, clip: Path, question: str) -> dict:
        try:
            result, timing = worker.verify.remote(pdf.read_bytes(), clip.read_bytes(), question)
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError("GPU request failed") from exc
        if stats is not None:
            stats.append(timing)
        return result

    return create_app(remote_verify=invoke, web_dir=web_dir)


@app.local_entrypoint()
def smoke():
    from fastapi.testclient import TestClient

    from pagetoframe.api.examples import QUESTION

    models = cache_models.remote()
    stats, runs = [], {}
    with TestClient(make_review_app(stats=stats)) as client:
        video = client.get("/assets/parcel.mp4").raise_for_status().content
        for color, expected in (("blue", "Mismatch"), ("orange", "Match")):
            guide = client.get(f"/api/examples/{color}/guide.pdf").raise_for_status().content
            start = perf_counter()
            response = client.post(
                "/api/verify",
                data={"question": QUESTION},
                files={"guide": ("guide.pdf", guide), "video": ("parcel.mp4", video)},
            )
            elapsed = round(perf_counter() - start, 3)
            if response.status_code != 200:
                raise RuntimeError(f"Upload failed ({response.status_code}): {response.text[:300]}")
            payload = response.json()
            review = payload["review"]
            if review["source"] != "inference" or len(stats) != len(runs) + 1:
                raise RuntimeError("The request did not reach the inference worker.")
            rule, obs = review["requirement"], review["observation"]
            timing = stats[-1]
            checks = {
                "guide": rule["value"] == color and rule["page_id"] == "P2",
                "preview": bool(payload["page_png_base64"]),
                "observation": obs["value"] == "orange" and obs["window"] is not None,
                "verdict": review["verdict"] == expected,
            }
            runs[color] = dict(review=review, worker=timing, request_s=elapsed, checks=checks)
            print(color, review["verdict"], rule["page_id"], obs["value"], obs["window"])
            print("Request (s)", elapsed, "Worker", timing, "Checks", checks)

    passed = all(all(r["checks"].values()) for r in runs.values())
    out = Path("outputs/modal_smoke")
    out.mkdir(parents=True, exist_ok=True)
    path = out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ.json")
    report = dict(models=models, runs=runs, checks_passed=passed)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", path)
    if not passed:
        raise RuntimeError("Model checks failed. Inspect the saved evidence before deploying.")
