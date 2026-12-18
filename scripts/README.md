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

Both full-video runs must pass the interval check. For color queries, the pipeline
ranks supported windows by the number of distinct detections, then mean score,
then earliest time. It checks the top window for full-video requests and each
supported window for controlled requests. A false detection in the top window
can still hide a better view in another window. Count queries keep all candidates.

With inference revision `blind-category-v2`, the detector still receives the
subject. Qwen then classifies the proposed crops alongside their original frames
using one fixed category list for every request. The classifier receives neither
the requested category nor the PDF. Python compares the returned label to the
requested subject before allowing a color observation. An unrelated or uncertain
label blocks that window. The classifier can still mistake one object for another.

Inspect `color_support` for the detector hits, `subject_labels` for the category,
`subject_checks` for the comparison, and `observer_ids` for the surviving windows.
Only `observation.window` is the final video citation.

Color decoding is constrained. Counts first use the original free JSON prompt.
An invalid answer or an unshown window triggers one constrained retry on the
same frames. A valid abstention stops the process. Both zero and multi-digit
counts require a shown window. Valid JSON alone cannot establish count accuracy.

The reader first sees rendered pages. After `invalid_output` or
`unverified_source`, it gets one text-only retry with the original page IDs
and lines mentioning the subject. Both attempts use the same full-document
source checks. A missing rule requires an explicit null pair and no supported
or ambiguous rule in the source.

If injecting your own backends, use `identify_subject(pairs)` to return a category
from `SUBJECT_LABELS`. The `recheck_document(pages, target)` callback now receives
extracted page texts. Both count callbacks receive `(target, prompt, frames)`.

## Verify a guide and a video

From a local checkout with CUDA, install the inference dependencies once.

```shell
python -m pip install -e ".[inference]"
python -m pagetoframe verify --pdf guide.pdf --video clip.mp4 --question "What color is the cap?"
```

The default mode ranks the full clip using a neutral query. For controlled comparisons, append `--windows '{"W01":[0,4],"W02":[8,12]}'` in a shell that preserves JSON quotes. Use `--output outputs/example.json` to save the full response and print a short summary. Existing output files are protected. The default persistent cache lives under `cache/siglip`. Use `--detector-batch 1` to reduce detector memory demand.

The reader renders up to three PDF pages. An extracted rule must also match the source text. Scanned guides without verifiable text can lead to abstention. The observer receives only the neutral prompt and selected images. Color queries use object crops. Visible counts use the original sampled frames. The provisional color policy requires two detections with score at least 0.50 across at least 0.5 seconds. Evaluate this trade-off on development data before freezing it.

Read the citation from `observation.window`. It is null when there is no verified observation. The list in `candidates_s` is the search shortlist. The M3 adapter is used only by benchmark QA. The verification command always loads the base Qwen checkpoint.

## Full-video reliability on development clips

Keep the private `verification_dev_v2.json` in the Drive project's `manifests` directory.
It defines 11 short guides and 16 cases on eight clips. This is a development check.
The existing benchmark and joint test reports remain unchanged.

On Colab, use the installation cell above with the new commit, then run this cell.

```python
root = "/content/drive/MyDrive/PageToFrame"
!python -m pagetoframe.evaluation.run_dev --root "{root}" --manifest "{root}/manifests/verification_dev_v2.json"
```

Use `--skip-probe` to run all cases without repeating the batch timing experiment.
Omit the flag later to add those timings to a completed run. The manifest and
scoring rules stay fixed. A code change creates a new run directory. In the
private `progress.json`, `raw_replies.document` records attempts in order.
`raw_replies.video_attempts` contains all count or color attempts.
`raw_replies.video` is the final reply or null when the observer was skipped. The normal
verification command omits these replies.

Append `--check-only` for a CPU input check. The runner verifies split membership and
clip hashes, stages local videos and renders the PDFs. Inference reads the full clip,
the PDF and one question per request. R4 selects candidates independently of the
reference. The base Qwen checkpoint handles both evidence sources in separate calls.

- A guide earns one point when every use returns the correct value and page, or
  explicitly reports a missing rule for an absent requirement.
- Each answerable case requires the right document, observation, interval and verdict.
  A color needs at least two qualifying detections at least 0.5 seconds apart inside
  the annotated interval. A count requires a cited window within the reviewed span.
  `all` means the reviewed samples support the same reference across the clip.
- Missing evidence has two scores. Abstention checks the verdict. Strict scoring
  also requires a correct result from both sources, including the missing side.
  A verified count of zero is a value.
- Each guide swap runs both observers independently. There are six guide pairs and
  three clip pairs. Cases reuse clips, so the counts describe a small curated set.

Each completed prediction is checkpointed under `outputs/reliability_dev/<run-id>/`.
Repeat the command to resume the same code, inputs, GPU type and package versions.
A new process rebuilds its local index only for pending clips. Keep the manifest,
`progress.json` and `summary.json` private. The summary separates initial indexing
from requests reusing the index. Model loading and the detector probe are timed separately.

Scored requests use detector batch 2. After scoring, the probe warms up batch sizes
1, 2 and 4 and rotates their order on the same retrieved frames per color scene.
It reports throughput, peak allocated GPU memory with the other models resident,
and changes in qualifying timestamps relative to batch 2. Equal timestamps alone
cannot establish identical boxes, scores or verdicts.

## Frozen full-video reliability test

> Use [commit adc87cb5](https://github.com/mdmohsin212/PageToFrame/tree/adc87cb50a46d7d573861586cd9253071ed2035a)
> for this run. The web service changes the package fingerprint.
> See [the recorded results](../reports/joint/README.md) to review the completed test.

Use this separate evaluation after development. The selected revision is
`blind-category-v2` with the base Qwen checkpoint, R4 hybrid retrieval,
detector batch 2 and the development scoring rules. The benchmark adapter
is disabled. The original notebook evaluations stay separate.

Keep `verification_dev_v2.json` and `verification_test_v2.json` in the private
Drive project's `manifests/` folder. Install the Git revision containing the
frozen runner using Cell 1 above. Run this cell once on a T4.

```python
root = "/content/drive/MyDrive/PageToFrame"
!python -m pagetoframe.evaluation.run_holdout --root "{root}"
```

The command checks the installed Python source, both manifests, split overlap,
clip hashes and PDF generation before loading models. Append `--check-only`
to stop after validation. The test manifest pins the source digest. The runner
pins the test definitions excluding that digest, and the development manifest.
Use the frozen Git revision to reproduce this run after further development.

The 18 controlled requests use 12 guides and nine additional clips. The reference
labels come from the guides and a review of sampled video frames. For color,
`all` allows any interval with the required detections of the same target color,
including clips where the object leaves the frame. For counts it describes
a stable reference across the sampled windows. Questions provide no expected
value or preferred time. There are six guide swaps and three clip swaps.

| Measure | Predefined goal | Minimum on this set |
| --- | --- | --- |
| D1 requirement and page | At least 85% | 11 of 12 guides |
| Grounded verdict | At least 80% | 10 of 12 answerable cases |
| Confident decision on missing evidence | Zero | 0 of 6 cases |

Report the strict missing count separately for the three missing rules and
three absent objects. A correct abstention alone earns no strict credit.
The cases share clips and guides. Report raw counts and avoid extrapolating
them to general video verification.

Use a single runtime. Each response is saved under
`outputs/reliability_test/9fc32133adeddd66/`. If interrupted, repeat the command
with the same revision, dependencies and GPU type. The saved identity prevents
mixing runs. A completed run verifies its saved scores and skips inference.
Keep both JSON files private. Use the original results even if a goal is missed.
