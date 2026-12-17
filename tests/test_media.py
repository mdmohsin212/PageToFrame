from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.media import decode
from pagetoframe.media.windows import index_times, sample_times, window_grid


def fake_clip(monkeypatch, times, start=0):
    stream = SimpleNamespace(start_time=start, time_base=1, duration=4)
    frames = [SimpleNamespace(time=t, to_image=lambda: Image.new("RGB", (512, 256))) for t in times]
    video = SimpleNamespace(
        streams=SimpleNamespace(video=[stream]), decode=lambda s: iter(frames), duration=None
    )
    monkeypatch.setattr(decode.av, "open", lambda path: nullcontext(video))
    return video


@pytest.mark.parametrize("duration", [True, -1, 0, float("inf"), float("nan")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        window_grid(duration)


def test_fractional_tail_and_near_duplicate_start():
    assert window_grid(1.5) == (Interval(0, 1.5),)
    assert window_grid(6.25) == (Interval(0, 4), Interval(2, 6), Interval(2.25, 6.25))
    assert len(window_grid(8.0000001)) == 3


def test_sparse_dense_short_union_and_qwen_midpoints():
    assert sample_times(Interval(2, 6)) == (2.5, 3.5, 4.5, 5.5)
    assert index_times(4) == (0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2.25, 2.5, 2.75, 3.25, 3.5, 3.75)
    assert index_times(2.25) == tuple(sorted(set(index_times(2.25))))
    with pytest.raises(ValueError):
        sample_times(Interval(0, 2), 0)


def test_duration_falls_back_to_container_but_requires_video(monkeypatch):
    video = fake_clip(monkeypatch, [])
    assert decode.clip_duration("x") == 4
    video.streams.video[0].duration = None
    video.duration = 2 * decode.av.time_base
    assert decode.clip_duration("x") == 2
    video.duration = 0
    with pytest.raises(ValueError, match="duration"):
        decode.clip_duration("x")
    video.streams.video.clear()
    with pytest.raises(ValueError, match="stream"):
        decode.clip_duration("x")


def test_offset_and_resize_are_specific_to_the_consumer(monkeypatch):
    fake_clip(monkeypatch, [None, 10.125, 10.625, 11.625, 12.625, 13.625], start=10)
    first, second = decode.index_frames("x", [0.1, 0.5])
    assert (first.time_s, second.time_s) == (0.125, 0.625)
    assert first.image.size == (512, 256)
    group = decode.decode_windows("x", {"W02": Interval(0, 4)})["W02"]
    assert tuple(f.time_s for f in group) == (0.5, 1.5, 2.5, 3.5)
    assert group[0].image.size == (384, 192)


def test_one_unused_index_frame_can_rescue_a_short_tail(monkeypatch, caplog):
    fake_clip(monkeypatch, [0, 0.5, 1.375])
    first, last = decode.index_frames("x", [0.5, 1.5])
    assert not first.fallback and last.fallback
    assert (last.target_s, last.time_s) == (1.5, 1.375)
    assert "final index target" in caplog.text


@pytest.mark.parametrize(
    ("times", "targets"),
    [
        ([0, 0.75], [0.5]),
        ([0, 0.25], [0.5]),
        ([0, 0.5], [0.5, 0.6]),
        ([0, 0.5, 0.6], [0.5, 0.7, 0.8]),
        ([None], [0.5]),
        ([], []),
        ([], [-1]),
        ([], [0.5, 0.5]),
        ([], [0.6, 0.5]),
        ([], [float("nan")]),
    ],
)
def test_bad_index_targets_and_unrecoverable_gaps(monkeypatch, times, targets):
    fake_clip(monkeypatch, times)
    with pytest.raises(ValueError):
        list(decode.index_frames("x", targets))


@pytest.mark.parametrize("end", [3.45, 4.0])
def test_qwen_never_pads_or_uses_an_exclusive_end(monkeypatch, end):
    fake_clip(monkeypatch, [0, 0.5, 1.5, 2.5, end])
    with pytest.raises(ValueError):
        decode.decode_windows("x", {"W01": Interval(0, 4)})


@pytest.mark.parametrize("count", [0, 5])
def test_qwen_window_budget(count):
    with pytest.raises(ValueError):
        decode.decode_windows("x", {str(i): Interval(i, i + 4) for i in range(count)})
