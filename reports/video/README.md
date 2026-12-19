# Video grounding on a fixed frame budget

The [held-out configuration](v2/heldout_08/frozen_config.json) fixes the 120-video sample, model revisions, prompt, decoding and scoring. M1 and M2 change which windows reach Qwen. M3 uses the M2 windows and the [QA-only adapter](m3/full_1000_v1/run_config.json). The PDF workflow uses the base checkpoint.

## What limits grounded QA?

Of 656 M3 questions, **204** had both a correct answer and supporting interval. **394 of the 452 failures** occurred before the final answer check.

| First failed check | Questions | Interpretation |
| --- | ---: | --- |
| Pool coverage | 45 | No candidate interval met the overlap rule. |
| Retrieval | 171 | The pool contained evidence but the shortlist missed it. |
| Selection | 178 | The shortlist contained evidence but the chosen interval missed it. |
| Answer | 58 | The selected interval passed but the answer was wrong. |

These categories are mutually exclusive. An early miss may also have a wrong answer. The shortlist covered 440 questions. Qwen picked a qualifying interval in 262 of those (59.55%). [Source counts](../final_10/0a49b7fc9a_691fed8761/video_outcomes.csv)

![Grounded QA by split and paired test changes](../final_10/0a49b7fc9a_691fed8761/grounded_comparison.png)

## What the comparisons support

- M2 gained 1.220 points over M1 in grounded QA (95% CI −1.600 to +3.889). The five-point target was missed. QA changed by −0.915 points.
- M3 gained 6.250 points in QA and 3.506 points in grounded QA over M2. Its evidence change was −0.152 points (95% CI −2.553 to +2.229). The clearest improvement was answer selection.
- A future study could separate short-event coverage from evidence selection on fresh development clips. Preserve the held-out predictions for this comparison.

## Scoring and compute

Four candidate windows with four frames each give a 16-frame QA budget. R4 ranks candidates with SigLIP2, prefers a second diverse window, and fills the remaining slots from uniform anchors. Retrieval indexing is an additional cost.

An evidence hit requires the maximum intersection over prediction across reference spans to reach 0.5. For example, two seconds of overlap in a four-second prediction qualify. Hit@4 evaluates all shown windows. Grounded QA evaluates the chosen window and answer together. Paired confidence intervals resample videos 20,000 times with seed 42.

The indexed P95 estimate for M3 was 6.26 s. It excludes initial indexing and PDF processing. See the [timing table](../final_10/0a49b7fc9a_691fed8761/compute.csv), [paired intervals](../final_10/0a49b7fc9a_691fed8761/paired_test.csv) and [ledger of experiment records](../README.md#experiment-records).
