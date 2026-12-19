import base64
import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from pagetoframe.api import app as api
from pagetoframe.api.examples import guide_pdf
from pagetoframe.api.replay import build, record
from pagetoframe.verification.pipeline import VerificationPipeline


class Encoder:
    model_id, revision, preprocessing = "test", "1", "rgb"

    def encode_images(self, images):
        return np.ones((len(images), 2), dtype=np.float32)

    def encode_texts(self, texts):
        assert texts == ["how many people are clearly visible at the same time?"]
        return np.ones((1, 2), dtype=np.float32)


def count_pdf() -> bytes:
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 40), "Visible people count = 0")
        return doc.tobytes()


@pytest.fixture(scope="module")
def demo():
    with TestClient(api.app) as client:
        yield client


@pytest.mark.parametrize(
    ("guide", "expected", "value"),
    [
        ("blue", "Mismatch", "blue"),
        ("orange", "Match", "orange"),
        ("unspecified", "Insufficient evidence", None),
    ],
)
def test_example_keeps_the_same_video_and_checks_the_pdf(demo, guide, expected, value):
    url = f"/api/examples/{guide}"
    data = demo.get(url).json()
    result = data["review"]
    assert result["source"] == "example" and result["inference_revision"] is None
    assert result["verdict"] == expected
    assert result["observation"]["value"] == "orange"
    assert result["observation"]["window"]["interval"] == {"start_s": 2, "end_s": 6}
    assert result["requirement"]["value"] == value
    with pymupdf.open(stream=demo.get(url + "/guide.pdf").content) as doc:
        assert len(doc) == data["page_count"] == 2
        if value:
            assert result["requirement"]["page_id"] == "P2"
            assert result["requirement"]["quote"] in doc[1].get_text()
            assert base64.b64decode(data["page_png_base64"]).startswith(b"\x89PNG")
        else:
            assert data["page_png_base64"] is None
            assert result["reasons"] == ["document.missing_rule"]


def test_demo_is_read_only_and_video_supports_seeking(demo):
    assert demo.get("/api/health").json() == {"mode": "example"}
    assert demo.post("/api/verify").status_code == 503
    assert "PageToFrame" in demo.get("/").text
    response = demo.get("/assets/parcel.mp4", headers={"Range": "bytes=0-15"})
    assert response.status_code == 206 and response.content[4:8] == b"ftyp"
    assert demo.get("/assets/README.md").status_code == 404
    assert demo.get("/api/examples/unknown").status_code == 422


def test_uploaded_count_runs_pipeline_and_cleans_up():
    paths, loads = [], []

    def reader(path, target):
        paths.append(path)
        assert path.name == "guide.pdf"
        return {"expected_value": 0, "page_id": "P1"}

    def observe(target, question, frames):
        assert target.subject == "people" and len(frames["W01"]) == 4
        return {"observed_value": 0, "evidence_window_id": "W01"}

    def load():
        loads.append(1)
        return VerificationPipeline(reader, observe, encoder=Encoder())

    with TestClient(api.create_app(load)) as client:
        assert client.get("/api/health").json()["mode"] == "inference"
        video = (api._web_dir() / "parcel.mp4").read_bytes()
        files = {"guide": ("../bad.pdf", count_pdf()), "video": ("trip.mp4", video)}
        for _ in range(2):
            response = client.post(
                "/api/verify", files=files, data={"question": "How many people are visible?"}
            )
            assert response.status_code == 200, response.text[:200]
            review = response.json()["review"]
            assert review["source"] == "inference" and review["verdict"] == "Match"
            assert review["observation"]["value"] == 0
            assert review["observation"]["window"]["window_id"] == "W01"
            assert "raw_replies" not in review and "candidates_s" not in review
        assert len(loads) == 1 and len(set(paths)) == 2
        assert all(not path.parent.exists() for path in paths)


@pytest.fixture(scope="module")
def live():
    with TestClient(api.create_app(lambda: object())) as client:
        yield client


@pytest.mark.parametrize(
    ("guide", "clip", "question", "code"),
    [
        (b"", b"", "What color is the box?", 422),
        (b"bad", b"bad", "What color is the box?", 415),
        (b"%PDF-bad", b"0000ftyp", "What color is the box?", 422),
        (guide_pdf("blue"), b"bad", "What color is the box?", 415),
        (guide_pdf("blue"), b"0000ftypbad", "What color is the box?", 422),
        (b"", b"", "What is happening?", 422),
    ],
)
def test_bad_inputs_fail_before_inference(live, guide, clip, question, code):
    files = {"guide": ("g.pdf", guide), "video": ("v.mp4", clip)}
    response = live.post("/api/verify", files=files, data={"question": question})
    assert response.status_code == code and "verdict" not in response.text


def test_upload_limits_and_cross_site_submission(live, monkeypatch):
    assert live.post("/api/verify", headers={"content-length": "99999999"}).status_code == 413
    for site in ("cross-site", "same-site"):
        assert live.post("/api/verify", headers={"sec-fetch-site": site}).status_code == 403
    files = {"guide": ("g.pdf", count_pdf()), "video": ("v.mp4", b"0000ftyp")}
    with monkeypatch.context() as m:
        m.setattr(api, "GUIDE_LIMIT", 100)
        assert (
            live.post(
                "/api/verify", files=files, data={"question": "What color is the box?"}
            ).status_code
            == 413
        )


def test_failure_releases_worker_and_removes_files(live, monkeypatch):
    data = {"question": "How many people are visible?"}
    files = {
        "guide": ("g.pdf", count_pdf()),
        "video": ("v.mp4", (api._web_dir() / "parcel.mp4").read_bytes()),
    }
    attempts = []

    def fail(pipeline, pdf: Path, video: Path, question):
        attempts.append(pdf.parent)
        assert live.post("/api/verify", files=files, data=data).status_code == 409
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr(api, "run_verification", fail)
    for _ in range(2):
        result = live.post("/api/verify", files=files, data=data)
        assert result.status_code == 503 and "private diagnostic" not in result.text
    assert len(attempts) == 2 and all(not path.exists() for path in attempts)


def test_app_requires_one_inference_backend_at_most():
    with pytest.raises(ValueError, match="one inference backend"):
        api.create_app(lambda: None, remote_verify=lambda *_: {})


def test_only_validated_uploads_reach_the_remote_worker():
    from pagetoframe.api.examples import QUESTION

    paths = []

    def remote(pdf, clip, question):
        assert question == QUESTION
        assert clip.read_bytes() == video
        paths.extend([pdf, clip])
        result = api.example_review("blue", pdf).model_dump(exclude={"question", "source"})
        return {**result, "inference_revision": "test-worker"}

    with TestClient(api.create_app(remote_verify=remote)) as client:
        assert client.get("/api/health").json()["mode"] == "inference"
        video = client.get("/assets/parcel.mp4").content
        assert client.get("/api/examples/blue").json()["review"]["source"] == "example"

        def upload(data):
            return client.post(
                "/api/verify",
                data={"question": QUESTION},
                files={"guide": ("x.pdf", data), "video": ("y.mp4", video)},
            )

        assert upload(b"%PDF-bad").status_code == 422
        assert not paths
        result = upload(guide_pdf("blue")).raise_for_status().json()
        assert result["review"]["source"] == "inference"
        assert result["review"]["inference_revision"] == "test-worker"
        assert result["page_png_base64"]
        assert len(paths) == 2 and not any(p.exists() for p in paths)


@pytest.fixture
def parcel_exports(demo, tmp_path):
    # Fixture outputs exercise the packager without invoking an external worker.
    paths = {}
    for key in ("blue", "orange", "unspecified"):
        review = demo.get(f"/api/examples/{key}").json()["review"]
        review.update(source="inference", inference_revision="test-only")
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(review), encoding="utf-8")
        paths[key] = path
    return paths


def test_portable_replay_includes_only_the_expected_assets(parcel_exports):
    html = build(**parcel_exports)
    assert 'src="/assets/' not in html and 'href="/assets/' not in html
    encoded = html.split('id="recording">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(encoded)
    assert base64.b64decode(payload["clip"]) == (api._web_dir() / "parcel.mp4").read_bytes()
    for key, path in parcel_exports.items():
        row = payload["examples"][key]
        assert row["review"] == json.loads(path.read_text(encoding="utf-8"))
        assert bool(row["page_png_base64"]) == (key != "unspecified")
        assert base64.b64decode(row["pdf"]) == guide_pdf(key)


def test_replay_rejects_swapped_guide_and_mixed_revisions(parcel_exports):
    with pytest.raises(ValueError, match="Citation"):
        record("blue", parcel_exports["orange"], 8)
    path = parcel_exports["orange"]
    path.write_text(
        path.read_text(encoding="utf-8").replace("test-only", "other"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="revisions"):
        build(**parcel_exports)


@pytest.mark.parametrize(
    "change",
    [{"source": "example"}, {"verdict": "Match"}, {"reasons": ["unexpected"]}, {"private": "data"}],
)
def test_replay_rejects_unrelated_or_inconsistent_data(parcel_exports, change):
    p = parcel_exports["blue"]
    raw = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**raw, **change}), encoding="utf-8")
    with pytest.raises(ValueError):
        record("blue", p, 8)
