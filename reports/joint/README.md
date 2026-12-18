# Document and video verification

## Frozen full-video evaluation

The system answered **18 of 18** controlled requests correctly. **15 of 18** also passed every evidence check. A reviewer should read both numbers. In three cases the system abstained for the right verdict but failed to establish that the guide lacked the requested rule.

| Measure | Count | Target | Outcome |
| --- | ---: | ---: | --- |
| D1 requirement and cited page, including absent rules | 9/12 | ≥85% | Missed (75%) |
| J1 grounded answerable cases | 12/12 | ≥80% | Met |
| Confident decisions with missing evidence | 0/6 | 0 | Met |
| Abstentions with missing evidence | 6/6 | | |
| Strict passes with missing evidence | 3/6 | | |
| Strict guide swaps | 6/6 | | |
| Strict clip swaps | 3/3 | | |

### Where evidence failed

The reader passed all nine explicit guides and none of the three guides missing the requested rule. An invalid reply or a proposed value without source support caused the comparator to abstain. Strict scoring requires a valid missing-rule response as well as correct video evidence.

| Case | Source check | Final reader response | Why the strict check failed |
| --- | --- | --- | --- |
| J13 | Unverified | White, page 2 | The guide provided no cup color. |
| J14 | Invalid output | “no”, page 1 | The reader used a string instead of a null value and page. |
| J15 | Unverified | 1, page 2 | The guide specified no visible people count. |

All three absent-object cases passed strictly. Video evidence passed in 18/18 requests, including justified absences. The nine clips recur across requests. These counts describe this small set and do not establish general reliability.

### Inputs and measurement

The test used 12 authored guides and nine additional NExT-GQA clips with manually reviewed frame samples. These are controlled pairings. They are separate from the 656-question video benchmark. The 12 answerable requests include six matches and six mismatches. The remaining six cover missing evidence. One guide receives credit only if every use is correct.

The base Qwen3-VL-2B-Instruct checkpoint read each guide and observed the video in separate calls. The observer saw a neutral question. SigLIP2 shortlisted windows across the full clip. Grounding DINO ran in batches of two for color queries. M3 was disabled. No test-dependent tuning followed the run.

| Tesla T4 | Requests | Median request time | Peak allocated memory |
| --- | ---: | ---: | ---: |
| New index | 9 | 13.115 s | 5.433 GiB |
| Reused index | 9 | 11.617 s | 5.432 GiB |

These medians exclude model loading. They do not measure browser latency or P95. The upload service builds a fresh index per request.

### Reproduction

The [frozen revision](https://github.com/mdmohsin212/PageToFrame/tree/adc87cb50a46d7d573861586cd9253071ed2035a) pins the package used in the private test. Its [runner instructions](https://github.com/mdmohsin212/PageToFrame/blob/adc87cb50a46d7d573861586cd9253071ed2035a/scripts/README.md#frozen-full-video-reliability-test) require authorized clips and private manifests. Later API files change the package digest. Keep the original check in place.

- Protocol `verification-test-v2`, inference revision `blind-category-v2`
- Test definition SHA-256 `9fc32133adeddd6603b3a9250ec9aa0a751c2b6f3d83683fe1d7665e9b1238d4`
- Package SHA-256 `c5b42af73f02929b33a0fbce2f967e69c0ed98376d531dfc55f16e90b3adb6b8`

### Earlier evaluation

[Notebook 09](heldout_09/joint_test_summary.json) measured the earlier controlled pipeline on different clips and guides. It recorded 5/10 checked guides, 8/12 grounded answerable cases, 0/6 strict missing cases and 13/18 correct verdicts. Both evaluations remain separate. Their difference cannot establish the size of a model improvement.
