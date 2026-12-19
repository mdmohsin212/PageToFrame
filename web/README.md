# Evidence review

Run these commands from the repository root inside a virtual environment.

## Example mode

```shell
python -m pip install -e ".[web]"
python -m uvicorn pagetoframe.api.app:app --host 127.0.0.1 --port 8000
```

Open [the review page](http://127.0.0.1:8000/). The example uses a synthetic Blender clip, a generated two-page PDF and scripted reader and observer responses. The source checker and comparator run on the example data. No benchmark material or model weights are needed.

- Choose the blue or orange guide, then the guide with no color rule. The same orange box appears in every case.
- Click the document preview to see the source quote. **Open PDF** requests the cited page when available. Browser PDF support varies.
- **Play evidence** plays seconds 2–6. The timeline and fullscreen controls let you inspect the rest of the clip.
- **Export JSON** saves the review with its origin and evidence references. Media and raw model replies are excluded.

## Live mode

Use a CUDA machine with compatible PyTorch and torchvision. Allow time and disk space for the first model download. Use one worker so a single model stack stays resident.

```shell
python -m pip install -e ".[web,inference]"
python -m uvicorn pagetoframe.api.app:live --factory --host 127.0.0.1 --port 8001
```

Open [the live service](http://127.0.0.1:8001/), then choose **Use your files**. The initial example is still scripted. The JSON field `source` reads `inference` only for the real verification route.

The local service accepts a text-readable PDF (1–3 pages, ≤8 MiB), an H.264 MP4 (≤64 MiB, ≤120 s, up to 1080p) and one English question (≤240 characters). Try “What color is the box?” or “How many people are visible?” The reader can abstain if the PDF lacks verifiable text.

| Endpoint | Behaviour |
| --- | --- |
| `GET /api/health` | Returns the active server mode. |
| `GET /api/examples/{key}` | Returns a scripted review for blue, orange or unspecified. |
| `POST /api/verify` | Accepts multipart fields `guide`, `video`, `question` in live mode. |
| `GET /docs` | Interactive API description. |

The response contains `review`, `page_count` and the cited page as `page_png_base64` when available. The UI plays the selected local video. The API stages uploads in a per-request temporary directory and disables the persistent embedding cache. An unavailable model, an upload problem or a busy worker returns an HTTP error. An evidence gap returns a review with an explanation.

The local Uvicorn app has no authentication. Keep it on localhost and use trusted input files. The [Modal wrapper](../deploy/README.md#modal-gpu-review) adds a password for invited reviewers. Closing the client does not cancel a running GPU call.

## Offline replay

For a portfolio review, open the standalone HTML in a browser with H.264 support. **Recorded inference** shows previously exported model responses. The viewer embeds the synthetic parcel clip and rebuilds the three sample PDF guides. Select a guide, open its PDF, play the reported interval or export the original review. The replay needs no server or GPU.

To reproduce the viewer, install the web extra and collect three JSON exports from live uploads using the supplied parcel clip and the question “Is the box the correct color?” Save one file per guide under the local `outputs/` directory and run the following command from the repository root.

```shell
python -m pagetoframe.api.replay --blue outputs/blue.json --orange outputs/orange.json --unspecified outputs/unspecified.json --output outputs/PageToFrame_replay.html
```

Use a new output filename for each build. The packager checks the schema, common revision, question, verified quotes, interval bounds and consistency of verdicts with the reported values. It cannot authenticate an export or identify the original uploaded bytes. Use only exports from the three public parcel templates. Review the embedded JSON before sharing. The offline file contains no upload service or credentials.

### Optional Colab check for the upload route

Use a fresh GPU runtime. Replace `COMMIT` with the Git SHA containing the web service. This runs inside Colab with no public server or Drive mount.

```python
%pip install -q "pagetoframe[web,inference] @ git+https://github.com/mdmohsin212/PageToFrame.git@COMMIT" "httpx2>=2,<3"
```

The next cell loads the production models once, then sends the sample files through the same upload route as the browser. The model can make mistakes. The scripted example score is never substituted for a live response.

```python
from fastapi.testclient import TestClient
from pagetoframe.api.app import live

with TestClient(live()) as client:
    pdf = client.get("/api/examples/blue/guide.pdf").content
    clip = client.get("/assets/parcel.mp4").content
    response = client.post(
        "/api/verify",
        files={"guide": ("guide.pdf", pdf), "video": ("parcel.mp4", clip)},
        data={"question": "Is the box the correct color?"},
    )
    response.raise_for_status()
    review = response.json()["review"]
    assert review["source"] == "inference"
    print(review)
```

Inspect the returned rule, observed color and citation. The guide calls for blue on page 2 and the clip shows an orange box. This is a smoke check outside both benchmarks.
