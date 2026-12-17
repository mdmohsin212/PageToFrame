# PageToFrame inference

Run from the repository root. Use a CUDA runtime with a matching PyTorch and torchvision installation. The first model load downloads the three pinned checkpoints. The CPU tests only need the `dev` extra.

## One development smoke run

Use a fresh Colab GPU runtime after the code is on GitHub. Use the same Git revision you tested locally. Replace `COMMIT` with the output of `git rev-parse HEAD`.

**Cell 1** mounts the private data and installs the package from GitHub. No Drive files are copied into Git.

```python
from google.colab import drive
drive.mount("/content/drive")
%pip install -q "pagetoframe[inference] @ git+https://github.com/mdmohsin212/PageToFrame.git@COMMIT"
```

**Cell 2** runs one development video and writes a new private report. It does not train or rescore either held-out set.

```python
from datetime import datetime, timezone
from pathlib import Path

root = Path("/content/drive/MyDrive/PageToFrame")
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = root / "outputs" / f"smoke-{stamp}.json"
!python -m pagetoframe smoke --root "{root}" --output "{out}"
```

The smoke run reads the pilot manifest, video 2401167740, the replay mug guide and the original M3_1000 adapter. It checks the adapter file hashes before loading the model. The report includes model revisions, package versions and timings.

| Run | What to look for |
| --- | --- |
| `full_cold` | The first full-video request builds an empty cache into a clip index. Model loading is timed separately. |
| `full_warm` | The same question reuses the index. The shortlist, verdict, values and citations should be stable. |
| `controlled` | The two development windows are fixed. The white mug should match P1 and W02 at 8–12 seconds. |
| `benchmark` | M1 uses uniform windows. M2 and M3 get the same R4 frames. M2 runs again with the adapter disabled to check for a changed prediction. |

Full-video IDs are local to the shortlist. The mug check looks for a supported detection in the development interval at 8–12 seconds. A failed evidence check returns exit code 1 after saving the report. Inspect the report before drawing conclusions. Matching the base prediction on this one question is a smoke check. It cannot establish model accuracy or latency percentiles.

In `verification-dev-v2`, both full-video runs must pass that same interval check. For color queries, the pipeline selects one supported window before asking Qwen for the color. It prefers more distinct frames with a qualifying detection, then higher mean detector score. Exact ties go to the earliest window. This development heuristic can miss a clearer view in another window. Controlled runs still show all supported windows. Count queries keep all candidates.

Inspect `color_support` for each candidate's status, qualifying timestamps and scores. `observer_ids` lists the windows sent to Qwen. Only `observation.window` is the final citation. The reference interval and guide value play no part in selecting the window.

## Verify a guide and a video

From a local checkout with CUDA, install the inference dependencies once.

```shell
python -m pip install -e ".[inference]"
python -m pagetoframe verify --pdf guide.pdf --video clip.mp4 --question "What color is the cap?"
```

The default mode ranks the full clip using a neutral query. For controlled comparisons, append `--windows '{"W01":[0,4],"W02":[8,12]}'` in a shell that preserves JSON quotes. Use `--output outputs/example.json` to save the full response and print a short summary. Existing output files are protected. The default persistent cache lives under `cache/siglip`. Use `--detector-batch 1` to reduce detector memory demand.

The reader renders up to three PDF pages. An extracted rule must also match the source text. Scanned guides without verifiable text can lead to abstention. The observer receives only the neutral prompt and selected images. Color queries use object crops. Visible counts use the original sampled frames. The provisional color policy requires two detections with score at least 0.50 across at least 0.5 seconds. Evaluate this trade-off on development data before freezing it.

Read the citation from `observation.window`. It is null when there is no verified observation. The list in `candidates_s` is the search shortlist. The M3 adapter is used only by benchmark QA. The verification command always loads the base Qwen checkpoint.
