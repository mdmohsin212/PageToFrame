import argparse
import json
from collections.abc import Collection, Mapping
from pathlib import Path

from pagetoframe.data.manifests import (
    Manifest,
    Split,
    clip_path,
    json_digest,
    load_manifest,
    normalize_id,
)

VIDEO_RUN = Path("reports/video/v2/heldout_08")
JOINT_RUN = Path("reports/joint/heldout_09")
DEV_RESULTS = Path("reports/replay_v2/joint/j1_dev/predictions_observer_v4_grounded.json")
FILES: dict[Split, Path] = {
    "pilot": Path("manifests/video_pilot.jsonl"),
    "val": Path("manifests/video_val.jsonl"),
    "train": Path("manifests/video_train_m3_candidates.jsonl"),
    "test": VIDEO_RUN / "video_test.jsonl",
}


def validate_disjoint(groups: Mapping[str, Collection[str | int]]) -> None:
    owners: dict[str, str] = {}
    for split, video_ids in groups.items():
        if isinstance(video_ids, (str, bytes)):
            raise ValueError(f"expected a collection of video IDs for {split}")

        for value in video_ids:
            video_id = normalize_id(value, "video_id")
            previous = owners.setdefault(video_id, split)
            if previous != split:
                raise ValueError(f"video {video_id} occurs in both {previous} and {split}")


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _frozen(plan_path: Path, summary_path: Path) -> dict:
    plan = _read(plan_path)
    if json_digest(plan) != _read(summary_path).get("run"):
        raise ValueError(f"{plan_path.name} does not match {summary_path.name}")
    return plan


def load_video_splits(root: Path) -> dict[Split, Manifest]:
    run = root / VIDEO_RUN
    frozen = _frozen(run / "frozen_config.json", run / "test_summary.json")
    manifests = {name: load_manifest(root / path, name) for name, path in FILES.items()}

    groups: dict[str, set[str]] = {name: set(m.sources) for name, m in manifests.items()}
    validate_disjoint(groups)

    expected = frozen["retriever"]["inputs"]
    for split, manifest in manifests.items():
        digest = frozen["manifest"] if split == "test" else expected[split]
        if manifest.fingerprint != digest:
            raise ValueError(f"{split} manifest differs from the frozen inputs of notebook 08")

    excluded = groups["pilot"] | groups["val"] | groups["train"]
    if json_digest(sorted(excluded)) != frozen["exclusions"]:
        raise ValueError("video exclusions do not match notebook 08")

    test = manifests["test"]
    if len(test.questions) != frozen["questions"] or len(test.sources) != frozen["videos"]:
        raise ValueError("test counts do not match notebook 08")

    return manifests


def _joint_sources(root: Path) -> dict[str, str]:
    run = root / JOINT_RUN
    frozen = _frozen(run / "frozen.json", run / "joint_test_summary.json")
    scenes = frozen["scenes"]

    if not isinstance(scenes, dict) or not isinstance(frozen["clips"], dict):
        raise ValueError("expected joint scene and clip inventories")
    if not scenes or scenes.keys() != frozen["clips"].keys():
        raise ValueError("joint scene IDs do not match the clip inventory")

    sources = {}
    for name, scene in scenes.items():
        if not isinstance(scene, list) or len(scene) != 4:
            raise ValueError(f"invalid joint scene {name}")

        path = clip_path(scene[0])
        video_id = Path(path).stem
        if video_id in sources:
            raise ValueError(f"duplicate joint source video {video_id}")
        sources[video_id] = path

    return sources


def _check_clips(root: Path, paths: Collection[str]) -> None:
    video_root = (root / "raw/nextgqa/videos").resolve()
    for relative in paths:
        path = (video_root / relative).resolve()
        if not path.is_relative_to(video_root):
            raise ValueError(f"clip outside the video directory: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"missing clip: {path}")


def audit_splits(
    root: Path, *, check_clips: bool = False, new_dev: Collection[str] = ()
) -> dict[str, int]:
    manifests = load_video_splits(root)
    groups: dict[str, set[str]] = {name: set(m.sources) for name, m in manifests.items()}
    joint = _joint_sources(root)
    groups["joint_test"] = set(joint)

    dev_ids = _read(root / DEV_RESULTS)["video_ids"]
    if not isinstance(dev_ids, list) or not dev_ids:
        raise ValueError("missing joint development video IDs")

    validate_disjoint(groups)
    non_pilot = {name: ids for name, ids in groups.items() if name != "pilot"}
    validate_disjoint({"joint_dev": dev_ids, **non_pilot})
    if new_dev:
        previous = set().union(*groups.values(), dev_ids)
        validate_disjoint({"previous": previous, "new_dev": new_dev})

    if check_clips:
        for manifest in manifests.values():
            _check_clips(root, manifest.sources.values())
        _check_clips(root, joint.values())

    return {name: len(ids) for name, ids in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="PageToFrame folder with manifests and reports")
    parser.add_argument("--check-clips", action="store_true", help="Check local MP4 files exist")
    args = parser.parse_args()

    try:
        counts = audit_splits(args.root, check_clips=args.check_clips)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"split audit failed: {exc}")
    for name, size in counts.items():
        print(f"{name:12} {size:4} videos")

    print(f"Verified {sum(counts.values())} distinct videos across five splits.")
    print("Clip files checked." if args.check_clips else "Metadata only. No MP4 files required.")


if __name__ == "__main__":
    main()
