# Data layout

- `raw/nextgqa/annotations/`: official QA tables, video ID mapping, and
  reference intervals (e.g. `val.csv` and `gsub_val.json`).
- `raw/nextgqa/videos/`: original clips. Keep their source IDs or record a path mapping.
- `raw/joint/guides/` and `raw/joint/videos/`: short guides and clips for the
  controlled document–video cases.
- `manifests/`: reproducible split membership and local relative paths.
- `processed/`: normalized metadata for local use.
- `cache/`: derived frames and embeddings that can be regenerated.

Start with a few NExT-GQA validation clips and metadata. Follow the
[official data instructions](https://github.com/doc-doc/NExT-GQA).
Raw media is obtained separately from QA and evidence annotations.
Acquire train media only if validation points to a useful QA adapter
experiment. Keep raw media out of Git.
