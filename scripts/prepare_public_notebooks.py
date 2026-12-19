import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

PREVIEWS = {
    "05a_m3_qlora_ablation.ipynb": {"11e9671b", "19fbed6e", "491dabad"},
    "05b_m3_full_qlora.ipynb": {"039fa3d9"},
    "10_final_evaluation_and_failure_analysis.ipynb": {"ddc68b32"},
}


def is_preview(output: dict) -> bool:
    data = output.get("data", {})
    text = "".join(output.get("text", ())).casefold()
    return (
        "image/png" in data
        or "<th>Question</th>" in "".join(data.get("text/html", ()))
        or any(marker in text for marker in ("question:", "gold answer:", "prompt ending"))
    )


def prepare(path: Path, ids: set[str]) -> tuple[str, int]:
    raw = path.read_bytes()
    doc = json.loads(raw)
    cells = [cell for cell in doc["cells"] if cell.get("id") in ids]
    if len(cells) != len(ids) or {cell["id"] for cell in cells} != ids:
        raise ValueError(f"{path.name} has different cell IDs. Review the notebook manually.")
    removed = 0
    for cell in cells:
        outputs = cell["outputs"]
        keep = [o for o in outputs if not is_preview(o)]
        removed += len(outputs) - len(keep)
        cell["outputs"] = keep
    newline = "\r\n" if b"\r\n" in raw else "\n"
    result = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    return result.replace("\n", newline), removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update the working tree")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "notebooks"
    plan = {folder / name: prepare(folder / name, ids) for name, ids in PREVIEWS.items()}
    for path, (result, removed) in plan.items():
        print(f"{path.name} | {removed} output blocks selected")
        if args.write and removed:
            with NamedTemporaryFile(dir=folder, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(result.encode("utf-8"))
            try:
                tmp.chmod(path.stat().st_mode)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    print("Working tree updated." if args.write else "Preview only. Use --write to apply.")


if __name__ == "__main__":
    main()
