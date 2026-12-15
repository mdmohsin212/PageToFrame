from collections.abc import Mapping

import numpy as np

from pagetoframe.data.manifests import QuestionKey
from pagetoframe.evaluation.video import VideoScore

PAIRED_METRICS = ("qa", "gqa", "evidence", "hit_at_4")


def paired_comparison(
    new: Mapping[QuestionKey, VideoScore],
    old: Mapping[QuestionKey, VideoScore],
    *,
    draws: int,
    seed: int,
) -> dict[str, dict]:
    if not new or new.keys() != old.keys():
        raise ValueError("both systems must have the same non-empty question set")
    if type(draws) is not int or draws <= 0:
        raise ValueError("draws must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    keys = sorted(new)
    videos = sorted({vid for vid, _ in keys})
    index = {vid: i for i, vid in enumerate(videos)}
    groups = [index[vid] for vid, _ in keys]

    sizes = np.bincount(groups)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(videos), size=(draws, len(videos)))
    denominators = sizes[samples].sum(axis=1)

    result = {}
    for metric in PAIRED_METRICS:
        changes = np.array(
            [int(getattr(new[k], metric)) - int(getattr(old[k], metric)) for k in keys]
        )

        totals = np.bincount(groups, weights=changes)
        bootstrap = 100 * totals[samples].sum(axis=1) / denominators

        result[metric] = {
            "delta_pp": round(100 * int(changes.sum()) / len(keys), 3),
            "ci95_pp": np.percentile(bootstrap, [2.5, 97.5]).round(3).tolist(),
            "gains": int(np.count_nonzero(changes > 0)),
            "drops": int(np.count_nonzero(changes < 0)),
        }
    return result
