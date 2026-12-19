# How to interpret the results

A verdict, a grounded result and a correct language-model answer measure different things. Choose the row that matches the claim.

| Evaluation | Inputs | Unit | Main result |
| --- | --- | --- | --- |
| [Held-out video QA](../reports/video/README.md) | Official NExT-GQA subset, no guides | 656 questions on 120 videos | M3 grounded 204/656 |
| [Notebook 09](../reports/joint/heldout_09/joint_test_summary.json) | 10 guides, 12 clips, two supplied windows per clip | 18 authored cases | 13 correct verdicts, 8 strict passes |
| [Full-video reliability](../reports/joint/README.md) | 12 guides, 9 other clips, retrieved windows | 18 authored cases | 18 correct verdicts, 15 strict passes |
| Hosted upload check | Three guide variants on one synthetic parcel clip | Three requests | Three expected verdicts, two verified page citations |

The two 18-case evaluations use different examples. They do not form a paired comparison. The parcel requests reuse one scene and are excluded from the test results.

## What a strict pass requires

On answerable requests the expected value, document page, observed value, acceptable interval and verdict must agree with the references. On missing evidence the missing source must also be classified correctly. A reader that proposes an unsupported answer can trigger an appropriate abstention and still fail the document check. The [scorer](../src/pagetoframe/evaluation/reliability.py) requires every use of a guide to pass before crediting that guide.

The full-video protocol used the base model, hybrid retrieval, a detector for color queries and a separate source check. It reached 12/12 grounded answerable cases and made zero confident decisions in six missing-evidence cases. It met two of three point targets. The [frozen report](../reports/joint/README.md) preserves the unsuccessful cases and the package revision for reproduction.

## What the deployed browser returned

All three uploaded reviews asked “Is the box the correct color?” and identified their inference revision as `blind-category-v2`. The guide changed while the observation remained orange in W01, 00:00–00:04. The page values below come from the exported responses.

| Guide | Document status | Page | Verdict |
| --- | --- | --- | --- |
| Orange | `verified` | P2 | Match |
| Blue | `verified` | P2 | Mismatch |
| No color rule | `unverified_source` | None | Insufficient evidence |

The third export contained no value, quote or page. Its reason was `document.unverified_source`. The reader did not explicitly identify a missing rule. This is why three correct outcomes should not be reported as three verified extractions.

The [CPU example](../src/pagetoframe/api/examples.py) scripts W02, 00:02–00:06. Window IDs belong to a particular shortlist. Compare the actual intervals and visible object when reviewing different runs. The [offline viewer](../web/README.md#offline-replay) uses the original exported observations and re-creates the example PDFs. Exports do not contain input hashes, so the association with the demo files relies on the operator who provided them.

## Reference settings

The [video index](../configs/video.yaml) and [verification index](../configs/verification.yaml) summarize the frozen settings for navigation. The benchmark reads the recorded artifacts. The deployed service takes its defaults from the [runtime](../src/pagetoframe/verification/runtime.py). Editing these two reference files does not change inference.

## Reproduction boundaries

1. Run the public CPU tests to check contracts, normalization, selection, abstention and HTTP handling.
2. With the private data root, run the [frozen audit](../tests/README.md#private-replay). It replays 1,968 video scores, 12 paired comparisons and the earlier 10-guide joint test against Notebook 10. It does not re-run model inference.
3. The full-video reliability run has its own manifest and package digest. Use the [original revision and instructions](../reports/joint/README.md#reproduction) to reproduce it. Leave its identity checks intact.
4. Treat a successful deployment check as evidence that the service worked on those inputs. Its timing includes a different set of operations from the indexed benchmark timings.
