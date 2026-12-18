# PageToFrame

**Document-guided video verification** · Compare one requirement in a short guide with one visible fact in a video. Inspect the cited PDF page and play the supporting interval before accepting the verdict.

![Example showing a blue box requirement and the orange box visible in the video](docs/PageToFrame_review.png)

## Try the example

Use Python 3.10–3.13 in a virtual environment. From the repository root run

```shell
python -m pip install -e ".[web]"
python -m uvicorn pagetoframe.api.app:app
```

Open [localhost:8000](http://127.0.0.1:8000/). Change the packing guide to see **Match**, **Mismatch** and **Insufficient evidence** on the same video. The example uses an original rendered clip and scripted model replies. The Python source checker and comparator are active.

[Live GPU verification and API](web/README.md) · [CPU container](deploy/README.md) · [Experiment commands](scripts/README.md)

## How it works

1. The document reader uses Qwen3-VL-2B-Instruct to extract one rule and checks it against the cited PDF text.
2. SigLIP2 ranks video windows. A separate call to the same base Qwen checkpoint receives a neutral question and up to 16 frames. Color checks also require temporal support from Grounding DINO.
3. Python compares normalized values and abstains when either source is unverified. The backend resolves the selected window to video timestamps.

The current scope is one object color or one visible count per question. Scanned pages, ambiguous requirements, occlusion and short events can prevent verification. The system does not establish procedural compliance or safety.

## Two evaluations

**Full-video verification.** On 18 controlled requests, the system produced 18 correct verdicts and passed all evidence checks in 15. It met the grounded accuracy and missing-evidence abstention targets. Checked requirement and page accuracy was 9/12 (75%), below the 85% target. It abstained on all three missing-rule cases without correctly identifying the absent rule. See [the full breakdown](reports/joint/README.md).

**Video QA.** A separate [NExT-GQA](https://github.com/doc-doc/NExT-GQA) subset contained 656 questions on 120 held-out videos. Grounded QA requires both the right answer and an interval meeting the overlap threshold. The benchmark has no paired PDF task.

| System | QA | Grounded QA |
| --- | ---: | ---: |
| M1 · Uniform windows | 425/656 (64.79%) | 173/656 (26.37%) |
| M2 · R4 hybrid retrieval | 419/656 (63.87%) | 181/656 (27.59%) |
| M3 · M2 with QA adapter | 460/656 (70.12%) | 204/656 (31.10%) |

Retrieval alone changed grounded QA by +1.22 percentage points (paired video bootstrap 95% CI −1.60 to +3.89), below the +5 point target. QLoRA on 1,000 train questions added +3.51 points over M2 (95% CI +1.03 to +6.13). M3 is used only for benchmark QA. [Frozen video summary](reports/video/v2/heldout_08/test_summary.json)

## Development

```shell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
python -m ruff format --check src tests
```

The CPU tests use fixtures and test doubles. Private replays require the original manifests and reports. The interactive examples are excluded from the evaluated sets. Model weights, raw data and private prediction records are excluded from the repository.
