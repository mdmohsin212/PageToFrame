# PageToFrame evaluation reports

PageToFrame asks two questions. Can a model find the right moment in a video? Can it use that moment and a cited PDF page to verify a requirement? Each question has its own test set and scoring rules.

[Verified results and run IDs](final_10/0a49b7fc9a_691fed8761/verified_summary.json) · [Video benchmark](#video-benchmark) · [Document and video verification](#document-and-video-verification) · [Experiment records](#experiment-records)

## Video benchmark

The held-out NExT-GQA subset contains **656 questions across 120 videos**. Each system uses Qwen3-VL-2B-Instruct with a budget of four windows and four frames per window.

| System | Window selection and model | QA | Grounded QA | Evidence | Hit@4 |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 | Uniform windows | 64.79% | 26.37% | 37.65% | 64.48% |
| M2 | SigLIP2 hybrid retrieval (`R4_hybrid`) | 63.87% | 27.59% | 40.09% | 67.07% |
| M3_1000 | M2 windows with a QLoRA adapter trained on 1,000 QA examples | 70.12% | 31.10% | 39.94% | 67.07% |

**QA** counts correct answers. **Evidence** requires at least half of the selected interval to overlap a single reference interval. **Grounded QA** requires both on the same question. **Hit@4** checks whether any shortlisted window meets the evidence threshold.

![Validation and test grounded QA, with paired test differences and 95% confidence intervals](final_10/0a49b7fc9a_691fed8761/grounded_comparison.png)

- **Primary comparison.** M2 gained 1.22 percentage points over M1 in grounded QA. The 95% confidence interval spans zero (−1.60 to +3.89). The gain fell short of the five-point target.
- **Fine-tuning.** M3_1000 gained 6.25 points in QA and 3.51 points in grounded QA over M2. Evidence accuracy changed by −0.15 points. Of 440 questions with a qualifying window on the shortlist, the model selected one in 262.

The paired intervals use 20,000 bootstrap samples drawn by video. The [paired comparisons](final_10/0a49b7fc9a_691fed8761/paired_test.csv) include gains and losses for each metric.

[Validation and test scores](final_10/0a49b7fc9a_691fed8761/video_metrics.csv) · [Failure counts](final_10/0a49b7fc9a_691fed8761/video_outcomes.csv) · [Targets](final_10/0a49b7fc9a_691fed8761/video_targets.csv) · [Runtime and GPU memory](final_10/0a49b7fc9a_691fed8761/compute.csv)

## Document and video verification

**Which run is this?** This section covers Notebook 09. The [later full-video evaluation](joint/README.md) used a different set of 18 cases, nine clips and twelve guides. It recorded 18 correct verdicts and 15 strict passes. The [protocol guide](../docs/experiment_protocol.md) explains why these scores stay separate.

The controlled test uses **18 cases, 10 guides and 12 clips**. Each clip has two preselected four-second windows. The reader extracts a color or visible-count rule and its page. A separate video call observes the scene without seeing the expected value. Python compares the two values.

| Check | Held-out result | Target |
| --- | ---: | ---: |
| D1 · Requirement and page after source checking | 5/10 (50.00%) | ≥85% |
| J1 · Correct verdict and both sources on answerable cases | 8/12 (66.67%) | ≥80% |
| J1 · Confident verdict with missing evidence | 1/6 | 0 cases |

All three targets were missed. **13/18 verdicts** matched the reference, while **8/18 cases** passed every check. The system abstained in five of six missing-evidence cases. None passed all evidence checks. In J17, the observer reported a white bucket when the bucket was absent, leading to a false Mismatch.

![Strict passes by case type and failures attributed to the PDF reader, video observer or both](final_10/0a49b7fc9a_691fed8761/joint_breakdown.png)

[All joint metrics and swap checks](final_10/0a49b7fc9a_691fed8761/joint_metrics.csv) · [Case-by-case verdicts](final_10/0a49b7fc9a_691fed8761/joint_cases.csv) · [Stage timings](final_10/0a49b7fc9a_691fed8761/joint_timing.csv)

## Experiment records

Pilot and validation results informed model selection. The two held-out evaluations used frozen settings. Notebook 10 checked 1,968 video scores and all 18 joint verdicts against the saved runs.

| Stage | Records |
| --- | --- |
| Pilot · 45 questions | [Blind and uniform baselines](final_10/0a49b7fc9a_691fed8761/pilot.csv) |
| [05b · QLoRA training](../notebooks/05b_m3_full_qlora.ipynb) | [Training settings](video/m3/full_1000_v1/run_config.json) · [Training results and adapter hashes](video/m3/full_1000_v1/trained.json) |
| [06 · Retrieval experiments](../notebooks/06_retrieval_optimization.ipynb) | [Protocol](video/v2/retrieval_06/protocol.json) · [Shortlist comparisons](video/v2/retrieval_06/retrieval_summary.json) |
| [07 · Paired validation](../notebooks/07_paired_validation.ipynb) | [Settings](video/v2/validation_07_R4_hybrid/run_config.json) · [344-question comparison](video/v2/validation_07_R4_hybrid/comparison344.json) |
| [08 · Video test](../notebooks/08_freeze_and_heldout_video_test.ipynb) | [Frozen configuration](video/v2/heldout_08/frozen_config.json) · [Scores and timing scope](video/v2/heldout_08/test_summary.json) |
| [09 · Joint test](../notebooks/09_document-video-heldout-test.ipynb) | [Document and verification results](joint/heldout_09/joint_test_summary.json) |
| [10 · Final evaluation](../notebooks/10_final_evaluation_and_failure_analysis.ipynb) | [Verified tables and charts](final_10/0a49b7fc9a_691fed8761/) |

## Reproducing the reports

The linked tables and charts can be reviewed directly on GitHub. Indexed video P95 includes amortized ranking time and excludes initial indexing. The joint timing table reports totals across processing stages.

To regenerate the full report, run notebook 10 with the original project data root and the complete saved runs. Keep the [dataset layout](../data/README.md), manifests, predictions, reference annotations and guide PDFs intact. The public export omits these inputs, model weights and the local HTML report, which embeds benchmark questions.
