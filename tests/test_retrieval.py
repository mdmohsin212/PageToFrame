import numpy as np
import pytest
from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.media.decode import Frame
from pagetoframe.media.windows import window_grid
from pagetoframe.retrieval import index
from pagetoframe.retrieval.selection import hybrid, uniform


class Encoder:
    model_id = "cpu-test"
    revision = "r1"
    preprocessing = "rgb-fp32"
    calls = 0

    def encode_images(self, images):
        self.calls += 1
        return np.array([[3, 0] if im.getpixel((0, 0))[0] else [0, 4] for im in images])

    def encode_texts(self, texts):
        self.texts = texts
        return np.array([[2, 0] if t == "first question" else [0, 5] for t in texts])


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    path = tmp_path / "clip"
    path.write_bytes(b"first clip")
    monkeypatch.setattr(index, "clip_duration", lambda path: 12)

    def frames(path, times):
        for t in times:
            yield Frame(t, t, Image.new("RGB", (2, 2), "red" if t < 2 else "blue"))

    monkeypatch.setattr(index, "index_frames", frames)
    return path, Encoder(), tmp_path / "cache"


def test_m1_and_hybrid_return_local_ids_in_time_order():
    pool = window_grid(18)
    assert list(uniform(pool).values()) == [pool[i] for i in (0, 2, 5, 7)]
    assert hybrid(pool, [0, 0, 0, 9, 8, 7, 0, 0]) == {
        "W01": pool[0],
        "W02": pool[3],
        "W03": pool[5],
        "W04": pool[7],
    }
    assert list(hybrid(pool, [0] * 8).values()) == [pool[i] for i in (0, 2, 5, 7)]


def test_hybrid_equal_distance_picks_earlier_anchor():
    pool = window_grid(16)
    assert list(hybrid(pool, [0, 9, 0, 0, 0, 8, 0]).values()) == [pool[i] for i in (0, 1, 2, 5)]


def test_dense_overlap_falls_back_to_next_ranked_candidate():
    pool = tuple(Interval(i * 0.1, 4 + i * 0.1) for i in range(5))
    choices = hybrid(pool, [1, 5, 4, 3, 2])
    assert pool[1] in choices.values() and pool[2] in choices.values()


@pytest.mark.parametrize("duration", [1, 6, 8])
def test_demo_short_clips_have_no_fake_windows(duration):
    pool = window_grid(duration)
    assert tuple(hybrid(pool, [0] * len(pool)).values()) == pool
    with pytest.raises(ValueError):
        uniform(pool, benchmark=True)
    with pytest.raises(ValueError):
        hybrid(pool, [0] * len(pool), benchmark=True)


@pytest.mark.parametrize("scores", [[0], [0, float("nan")], [float("inf"), 1]])
def test_invalid_ranking_inputs(scores):
    with pytest.raises(ValueError):
        hybrid(window_grid(6), scores)


def test_nonchronological_repeated_and_empty_pools():
    pool = window_grid(6)
    for invalid in (pool[::-1], pool * 2, []):
        with pytest.raises(ValueError):
            uniform(invalid)


def test_dense_means_keep_magnitude_and_question_order(inputs):
    path, model, _ = inputs
    clip = index.build_index(path, model)
    questions = [" First   QUESTION ", "second"]
    scores = index.dense_scores(clip, model, questions)
    assert model.texts == ["first question", "second"]
    np.testing.assert_allclose(scores, [[0.5, 0, 0, 0, 0], [0.5, 1, 1, 1, 1]])
    lists = index.retrieve(clip, model, questions, benchmark=True)
    assert lists == [hybrid(clip.pool, row) for row in scores]
    assert not clip.vectors.flags.writeable


def test_warm_cache_skips_decode_and_preserves_actual_times(inputs, monkeypatch):
    path, model, cache = inputs
    first = index.build_index(path, model, cache_dir=cache, batch_size=5)
    calls = model.calls
    assert calls > 1
    monkeypatch.setattr(index, "index_frames", lambda *a: pytest.fail("unexpected decode"))
    second = index.build_index(path, model, cache_dir=cache, batch_size=5)
    assert second.actual == first.actual == first.targets
    np.testing.assert_array_equal(first.vectors, second.vectors)
    index.retrieve(second, model, ["another question"])
    assert model.calls == calls


@pytest.mark.parametrize("change", ["model_id", "revision", "preprocessing", "batch", "bytes"])
def test_cache_identity(inputs, change):
    path, model, cache = inputs
    first = index.build_index(path, model, cache_dir=cache)
    if change == "bytes":
        path.write_bytes(b"new content")
    elif change != "batch":
        setattr(model, change, "other")
        with pytest.raises(ValueError, match="match"):
            index.retrieve(first, model, ["query"])
    index.build_index(path, model, cache_dir=cache, batch_size=8 if change == "batch" else 32)
    assert len(list(cache.glob("*.npz"))) == 2


@pytest.mark.parametrize("truncated", [True, False])
def test_reject_corrupt_cache(inputs, truncated):
    path, model, cache = inputs
    clip = index.build_index(path, model, cache_dir=cache)
    (dest,) = cache.glob("*.npz")
    if truncated:
        dest.write_bytes(b"broken")
    else:
        with np.load(dest, allow_pickle=False) as f:
            checksum = f["checksum"]
        np.savez(dest, actual=clip.actual, vectors=-clip.vectors, checksum=checksum)
    with pytest.raises(ValueError, match="invalid clip cache"):
        index.build_index(path, model, cache_dir=cache)


@pytest.mark.parametrize("bad", [[], [1], [[0, 0]], [[1, float("nan")]], [[float("inf"), 2]]])
def test_no_cache_for_bad_features(inputs, bad):
    path, model, cache = inputs
    model.encode_images = lambda images: (
        np.tile(bad, (len(images), 1)) if bad and isinstance(bad[0], list) else bad
    )
    with pytest.raises(ValueError):
        index.build_index(path, model, cache_dir=cache)
    assert not list(cache.glob("*"))


def test_missing_identity_bad_batch_and_invalid_text(inputs):
    path, model, _ = inputs
    with pytest.raises(ValueError):
        index.build_index(path, model, batch_size=0)
    clip = index.build_index(path, model)
    for invalid in ([], ["   "], "query"):
        with pytest.raises(ValueError):
            index.retrieve(clip, model, invalid)
    model.encode_texts = lambda texts: [[1, 2, 3]]
    with pytest.raises(ValueError, match="dimensions"):
        index.retrieve(clip, model, ["query"])
    model.revision = ""
    with pytest.raises(ValueError, match="identity"):
        index.build_index(path, model)
