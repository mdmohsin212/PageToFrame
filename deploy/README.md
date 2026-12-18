# Local example container

Build from the repository root with Docker BuildKit. The Dockerfile-specific ignore file keeps the context limited to source, packaging metadata and the public web assets.

```shell
docker build -f deploy/Dockerfile -t pagetoframe-demo .
docker run --rm -p 127.0.0.1:8000:8000 pagetoframe-demo
```

Open [PageToFrame](http://127.0.0.1:8000/). This image runs the scripted example on CPU. It requires no Drive mount or GPU. [Live uploads](../web/README.md#live-mode) use a separate CUDA process.

## Modal GPU review

Run from the repository root in a virtual environment. The two stages are independent. The first uses a private function and does not publish a URL. The second deploys an HTTPS endpoint with a shared password for a small, trusted review group.

### 1. Check the T4 privately

```powershell
python -m pip install -e ".[dev]" "modal==1.7.1"
python -m modal setup
python -m modal run -m deploy.modal_gpu::smoke
```

Skip setup if you are already authenticated to the intended workspace. The run uses Modal resources and can incur charges. The local machine needs no CUDA installation.

A CPU function downloads the pinned Qwen3-VL, SigLIP2 and Grounding DINO revisions to the `pagetoframe-weights-v1` Volume. The T4 worker mounts those weights read-only and loads the verification pipeline once per container. It uses the base Qwen checkpoint for both evidence sources. The M3 adapter belongs to the video QA experiment.

The local FastAPI test client submits the synthetic parcel video twice to `/api/verify`. Only the inputs come from the example. The remote worker runs full-clip inference. Inspect the saved reviews in `outputs/modal_smoke/`.

| Guide | Expected citation | Expected video | Expected verdict |
| --- | --- | --- | --- |
| Blue box | Blue on P2 | Orange box with a video interval | Mismatch |
| Orange box | Orange on P2 | Orange box with a video interval | Match |

The test checks the page, preview, observed color, existence of a window and verdict. Inspect the interval yourself for visual support. These two requests are a deployment check and do not enter the benchmark. The worker call counter should advance from 1 to 2 when the container is reused. Request time covers the API call including transfer and worker startup. Worker time covers verification only. The separate load measurement repeats in both records for a reused worker.

If any check fails, inspect the JSON and the Modal logs before deploying. Rerun the private command after changing the pinned models or switching workspaces.

### 2. Optional hosted review

1. In the same Modal workspace, create a Secret named `pagetoframe-review`. Set `PAGETOFRAME_PASSWORD` to a unique, randomly generated ASCII password of at least 24 characters. Keep it out of Git and command history.
2. When you intend to publish a password-protected endpoint, run the following command.

```powershell
python -m modal deploy -m deploy.modal_web
```

3. Open the HTTPS URL printed by Modal. Sign in as `reviewer` using the password from the Secret. The CPU service serves the scripted examples. Loading the page does not test GPU readiness.
4. Open the blue example PDF and save it. Use **Use your files** to submit that PDF with `web/parcel.mp4` and the question **Is the box the correct color?** Check the live inference label, cited page, video playback and JSON export.

The URL is internet-accessible. Use the shared password only for supervised reviews. This setup has no per-user accounts or spending quotas. A valid upload can start a GPU. The worker allows one container, zero warm reservations and a 60-second idle window. Stop the deployment from the Modal dashboard when reviews finish. The weights Volume persists independently.

Both uploads travel through Modal. The app uses temporary directories on the API host and worker, with no persistent video index or user uploads in the weights Volume. Use non-sensitive examples. The application limits guides to 8 MiB and three pages and H.264 MP4 clips to 64 MiB, 1080p and 120 seconds. Check the [web guide](../web/README.md) for supported questions.
