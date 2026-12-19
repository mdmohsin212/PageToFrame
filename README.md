# PageToFrame

**Check a PDF requirement against a short video.** PageToFrame shows the quoted rule and page, the observed value and a playable time interval. It returns **Match**, **Mismatch** or **Insufficient evidence**.

**[Open the interactive demo](https://mdmohsin212.github.io/PageToFrame/)** to explore recorded predictions. Switch guides to see how the verdict changes for the same video.

**[Live inference on Modal](deploy/README.md#modal-gpu-review)** runs on an NVIDIA Tesla T4 GPU. You can request access to the password-protected service to test your own files.

[Run locally](#try-the-demo) · [Architecture](#architecture) · [Evaluation](#evaluation) · [API](web/README.md) · [Release notes](https://github.com/mdmohsin212/PageToFrame/releases/tag/v0.1.0)

![The guide calls for a blue box on page two. The video shows an orange box.](docs/PageToFrame_review.png)

*Scripted example with a synthetic clip. The page preview and video controls let a reviewer inspect both sources.*

## Try the demo

**Offline replay.** [Download the HTML file](https://github.com/mdmohsin212/PageToFrame/releases/download/v0.1.0/PageToFrame_replay.html) and open it in Chrome or Edge. Switch guides, inspect the cited page and play the evidence. The three recorded model responses use the same synthetic clip. No installation or GPU is required.

**Local app.** From a checkout with a Python 3.10–3.13 virtual environment, run

```shell
python -m pip install -e ".[web]"
python -m uvicorn pagetoframe.api.app:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://127.0.0.1:8000/). Select **Open PDF** to inspect page 2, then **Play evidence**. Switch guides without changing the video.

| Guide | Video | Verdict |
| --- | --- | --- |
| Use a blue box. | Orange | Mismatch |
| Use an orange box. | Orange | Match |
| No color specified | Orange | Insufficient evidence |

**Choose a review mode.** The CPU example uses scripted model replies and a real source check. You can also [build an offline replay](web/README.md#offline-replay) from saved responses. [Live uploads](web/README.md#live-mode) run the models on a CUDA machine or a [password-protected Modal worker](deploy/README.md#modal-gpu-review). The initial page on a live server still shows an example until you submit files.

## Architecture

One Qwen3-VL-2B-Instruct checkpoint handles separate document and video calls. For “Is the box the correct color?” the observer receives a neutral question about the box. The expected color stays on the document side.

```mermaid
flowchart TD
    Q["One supported question"] --> T["Subject and attribute"]
    T --> R["Qwen document reader"]
    P["Rendered PDF pages"] --> R
    R --> C["Verify quote and page against PDF text"]
    T --> N["Neutral video question"]
    V["MP4 frames"] --> S["SigLIP2 hybrid retrieval"]
    N --> S
    S --> F{"Attribute"}
    F -->|Color| D["Grounding DINO and subject check"]
    D --> O["Qwen video observer"]
    F -->|Count| O
    N --> O
    O --> W["Resolve window ID to timestamps"]
    C --> A["Python comparator"]
    W --> A
    A --> U["Verdict, supporting evidence and reasons"]
```

[Window selection](src/pagetoframe/retrieval/selection.py) combines two relevance picks with coverage across the clip. The [verification pipeline](src/pagetoframe/verification/pipeline.py) uses up to four windows of four sampled frames each. For color queries, the detector checks support across frames and the model checks the object category before reporting a color. [The comparator](src/pagetoframe/verification/results.py) abstains if either source is unverified.

**Scope.** One color or visible count, one cited page and one interval. Use a 1–3 page guide with extractable text and an H.264 MP4 up to two minutes. Scans, brief actions, occlusion and ambiguous rules can prevent verification. A match addresses only the question asked.

## Evaluation

### Can the system verify a guide?

On **18 controlled full-video cases** using 12 authored guides and 9 clips, the system returned **18/18 correct verdicts**. **15/18** also passed all evidence checks.

| Check | Result |
| --- | ---: |
| Correct requirement and page, including absent rules | 9/12 |
| Grounded verdict on answerable requests | 12/12 |
| Abstained when evidence was missing | 6/6 |
| Strict passes when evidence was missing | 3/6 |

All three missing-rule cases exposed the same limitation. The system withheld a decision, but the reader did not establish that the requested rule was absent. The 75% document score missed the 85% goal. Repeated guides and clips limit what these counts can establish. [Case analysis and frozen revision](reports/joint/README.md)

The [earlier notebook evaluation](reports/README.md#document-and-video-verification) used different clips, guides and preselected windows. Its 8/18 strict result is a separate experiment. [Protocol and deployment checks](docs/experiment_protocol.md)

### Can the model find supporting video evidence?

On a separate [NExT-GQA](https://github.com/doc-doc/NExT-GQA) subset of **656 questions on 120 held-out videos**, grounded QA requires the correct option and at least 50% of the selected interval to overlap a reference span.

| System | Correct answers | Grounded answers | Correct evidence |
| --- | ---: | ---: | ---: |
| M1 · Uniform | 425 (64.79%) | 173 (26.37%) | 247 (37.65%) |
| M2 · Hybrid retrieval | 419 (63.87%) | 181 (27.59%) | 263 (40.09%) |
| M3 · M2 plus QA adapter | 460 (70.12%) | 204 (31.10%) | 262 (39.94%) |

Retrieval alone gained **1.22 percentage points** in grounded QA over uniform sampling (paired 95% CI −1.60 to +3.89). This missed the five-point target. QLoRA on 1,000 training questions added **3.51 points** over M2 (95% CI +1.03 to +6.13), while evidence accuracy stayed nearly flat. The adapter is used only in the QA benchmark.

[Why grounding still fails](reports/video/README.md) · [Paired comparisons](reports/final_10/0a49b7fc9a_691fed8761/paired_test.csv) · [Training settings](reports/video/m3/full_1000_v1/run_config.json)

## Reproduce and inspect

```shell
python -m pip install -e ".[dev]"
python -m ruff check src tests deploy scripts
python -m ruff format --check src tests deploy scripts
python -m pytest -q
```

The [CPU tests](tests/README.md) use fixtures and test doubles. The [public reports](reports/README.md) contain aggregate results. With the [original private artifacts](data/README.md) available, run `python -m pagetoframe.evaluation.audit PATH_TO_PROJECT_DATA` to replay the frozen scores. The [experiment commands](scripts/README.md) describe CUDA inference and the separate full-video test.

[Notebooks](notebooks/) · [Source](src/pagetoframe/) · [Release checklist](deploy/README.md#release-checklist)
