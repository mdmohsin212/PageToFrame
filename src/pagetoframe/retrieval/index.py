import hashlib
import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Protocol
from zipfile import BadZipFile

import av
import numpy as np
import PIL
from PIL import Image

from pagetoframe.contracts import Interval
from pagetoframe.media.decode import MAX_GAP_S, clip_duration, index_frames
from pagetoframe.media.windows import INDEX_SAMPLES, index_times, sample_times, window_grid
from pagetoframe.retrieval.selection import hybrid


class Encoder(Protocol):
    model_id: str
    revision: str
    preprocessing: str

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


def _identity(encoder: Encoder) -> tuple[str, str, str]:
    identity = (encoder.model_id, encoder.revision, encoder.preprocessing)
    if any(not isinstance(x, str) or not x.strip() for x in identity):
        raise ValueError("missing encoder identity")
    return identity


def _normalize(features: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != n or not values.shape[1]:
        raise ValueError("expected one feature vector per input")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("expected finite nonzero embeddings")
    return values / norms


@dataclass(frozen=True, slots=True, eq=False)
class ClipIndex:
    identity: tuple[str, str, str]
    pool: tuple[Interval, ...]
    targets: tuple[float, ...]
    actual: tuple[float, ...]
    vectors: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        v = self.vectors
        if (
            v.dtype != np.float32
            or v.ndim != 2
            or v.shape[0] != len(self.targets)
            or not np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError("invalid frame vectors")
        if not self.targets or len(self.actual) != len(self.targets):
            raise ValueError("missing frame timestamps")
        delta = np.asarray(self.actual) - np.asarray(self.targets)
        if (
            not np.isfinite(delta).all()
            or np.any(np.diff(self.actual) < 0)
            or np.any(abs(delta) >= MAX_GAP_S)
            or np.any(delta[:-1] < 0)
            or (delta[-1] < 0 and len(delta) > 1 and self.actual[-2] >= self.actual[-1])
        ):
            raise ValueError("invalid frame timestamps")
        v.setflags(write=False)


def _cache_key(path: Path, identity: tuple, times: tuple, batch_size: int) -> str:
    clip = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            clip.update(chunk)
    inputs = (
        "stream-pts-v1",
        MAX_GAP_S,
        av.__version__,
        PIL.__version__,
        np.__version__,
        clip.hexdigest(),
        identity,
        times,
        batch_size,
    )
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _checksum(key: str, actual: np.ndarray, vectors: np.ndarray) -> str:
    digest = hashlib.sha256(key.encode())
    for array in (actual, vectors):
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _load(path: Path, key: str) -> tuple[tuple[float, ...], np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as cached:
            actual, vectors = cached["actual"], cached["vectors"]
            if (
                actual.ndim != 1
                or actual.dtype != np.float64
                or cached["checksum"].item() != _checksum(key, actual, vectors)
            ):
                raise ValueError("checksum mismatch")
    except (ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        raise ValueError(f"invalid clip cache at {path}") from exc
    return tuple(actual.tolist()), vectors


def _save(path: Path, key: str, index: ClipIndex) -> None:
    actual = np.asarray(index.actual, dtype=np.float64)
    checksum = _checksum(key, actual, index.vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        np.savez(staging, actual=actual, vectors=index.vectors, checksum=checksum)
        staging.replace(path)


def build_index(
    path: Path | str, encoder: Encoder, *, cache_dir: Path | None = None, batch_size: int = 32
) -> ClipIndex:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    path = Path(path)
    identity = _identity(encoder)
    duration = clip_duration(path)
    pool, times = window_grid(duration), index_times(duration)

    if cache_dir is not None:
        key = _cache_key(path, identity, times, batch_size)
        cache = Path(cache_dir) / f"{key}.npz"
        if cache.exists():
            actual, vectors = _load(cache, key)
            return ClipIndex(identity, pool, times, actual, vectors)

    frames = index_frames(path, times)
    chunks, timestamps = [], []

    while batch := list(islice(frames, batch_size)):
        values = encoder.encode_images([f.image for f in batch])
        chunks.append(_normalize(values, len(batch)))
        timestamps.extend(f.time_s for f in batch)

    index = ClipIndex(identity, pool, times, tuple(timestamps), np.concatenate(chunks))
    if cache_dir is not None:
        _save(cache, key, index)
    return index


def dense_scores(index: ClipIndex, encoder: Encoder, questions: Sequence[str]) -> np.ndarray:
    if index.identity != _identity(encoder):
        raise ValueError("image and text encoders must match")
    if (
        isinstance(questions, str)
        or not questions
        or any(not isinstance(q, str) or not q.strip() for q in questions)
    ):
        raise ValueError("expected nonempty questions")

    texts = [" ".join(q.lower().split()) for q in questions]
    text = _normalize(encoder.encode_texts(texts), len(texts))

    if text.shape[1] != index.vectors.shape[1]:
        raise ValueError("image and text dimensions differ")

    pos = {t: i for i, t in enumerate(index.targets)}
    ids = [[pos[t] for t in sample_times(w, INDEX_SAMPLES)] for w in index.pool]
    return (index.vectors[ids].mean(axis=1) @ text.T).T


def retrieve(
    index: ClipIndex, encoder: Encoder, questions: Sequence[str], *, benchmark: bool = False
) -> list[dict[str, Interval]]:
    scores = dense_scores(index, encoder, questions)
    return [hybrid(index.pool, row, benchmark=benchmark) for row in scores]
