# PageToFrame tests

Run the CPU checks from the repository root with Python 3.10 or newer.

```shell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests deploy scripts
python -m ruff format --check src tests deploy scripts
```

The tests create small inputs locally and use no model weights, private dataset or GPU.
Keep tests for related behaviors together. Add a regression case to the relevant suite
when a bug is fixed.

| Suite | What the tests check |
| --- | --- |
| Media | Window boundaries, timestamp origins, resizing and the narrow end-of-clip exception for indexing |
| Retrieval | Uniform and R4 selection, tie handling, embedding normalization and cache invalidation |
| Verification pipeline | Real PDF parsing and video decoding with controlled model replies, guide and clip swaps, object evidence and abstention |
| Review API | Upload limits, unsupported input, cleanup, local and remote routing, replay consistency and packaging |
| Evaluation and data | Split isolation, interval scores, paired comparisons, strict joint scoring and replay integrity |

For a focused integration check, run `python -m pytest -q tests/test_pipeline.py`.
It exercises the model interfaces with test doubles. Model accuracy requires a separate evaluation.

## Private replay

With the original evaluation inputs and reports available locally, run
`python -m pagetoframe.evaluation.audit .` from the project root.
This checks the stored predictions against the frozen inputs and Notebook 10 summary.
It does not run inference or regenerate retrieval scores.
