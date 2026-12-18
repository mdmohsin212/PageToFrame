import argparse
import tempfile
from pathlib import Path

from pagetoframe.data.manifests import json_digest
from pagetoframe.data.splits import validate_disjoint
from pagetoframe.evaluation.run_dev import package_digest, run
from pagetoframe.evaluation.video import decode_record

DEV_DIGEST = "b278f7a828183f2dbba6a8ab0dd8eb8627084467f7d60bee10916964bb0d9aea"
TEST_DIGEST = "9fc32133adeddd6603b3a9250ec9aa0a751c2b6f3d83683fe1d7665e9b1238d4"


def _check_separation(dev: dict, test: dict) -> None:
    def ids(plan):
        return [Path(s["clip"]).stem for s in plan["scenes"].values()]

    validate_disjoint({"development": ids(dev), "held_out": ids(test)})
    hashes = {s["sha256"] for s in dev["scenes"].values()}
    if any(s["sha256"] in hashes for s in test["scenes"].values()):
        raise ValueError("development clip reused under a different ID")
    guides = {tuple(g["pages"]) for g in dev["guides"].values()}
    if any(tuple(g["pages"]) in guides for g in test["guides"].values()):
        raise ValueError("development guide reused in held-out evaluation")


def load_plan(root: Path) -> dict:
    folder = root / "manifests"
    dev = decode_record((folder / "verification_dev_v2.json").read_text(encoding="utf-8-sig"))
    test = decode_record((folder / "verification_test_v2.json").read_text(encoding="utf-8-sig"))

    if json_digest(dev) != DEV_DIGEST:
        raise ValueError("development manifest differs from the selected run")
    if test.pop("package_sha256", None) != package_digest():
        raise ValueError("install the frozen PageToFrame revision for this evaluation")
    if json_digest(test) != TEST_DIGEST:
        raise ValueError("held-out manifest differs from the frozen cases")
    _check_separation(dev, test)
    return test


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen full-video reliability test.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="validate sources without a GPU")
    args = parser.parse_args()
    plan = load_plan(args.root)
    with tempfile.TemporaryDirectory() as work:
        run(args.root, plan, Path(work), check_only=args.check_only, held_out=True)


if __name__ == "__main__":
    main()
