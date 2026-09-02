"""Check that the files and counts needed for project handoff are present."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def require(path: str) -> None:
    target = ROOT / path
    if not target.exists():
        raise SystemExit(f"MISSING: {path}")
    print(f"OK: {path}")


def count_jsonl(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> None:
    required = [
        "README.md",
        "AGENTS.md",
        "docs/给接手人的说明.md",
        "docs/三条实验启动命令.md",
        "docs/TEST_HANDOFF.md",
        "docs/TRAINING_HANDOFF.md",
        "docs/OUTPUTS_GLOSSARY.md",
        "docs/WRITE_AND_SFT_METHOD.md",
        "outputs/experiment_matrix_registry.md",
        "outputs/final_writer_answer_summary.html",
        "outputs/write_refinement_dense/write_refinement_progress.html",
        "preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/train.jsonl",
        "preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv/validation.jsonl",
    ]
    for path in required:
        require(path)

    data_dir = ROOT / "preference_optimization/training_materials/opus_round2_sft_preserve_teacher_sources_v1/no_ksv"
    train_rows = count_jsonl(data_dir / "train.jsonl")
    validation_rows = count_jsonl(data_dir / "validation.jsonl")
    if (train_rows, validation_rows) != (1770, 225):
        raise SystemExit(
            f"UNEXPECTED SFT COUNTS: train={train_rows}, validation={validation_rows}"
        )
    print(f"OK: SFT rows train={train_rows}, validation={validation_rows}")

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    stats = manifest.get("stats", {})
    if stats.get("records") != 1995 or stats.get("facts") != 28390:
        raise SystemExit(
            "UNEXPECTED MANIFEST COUNTS: "
            f"records={stats.get('records')}, facts={stats.get('facts')}"
        )
    print("OK: manifest records=1995, facts=28390")


if __name__ == "__main__":
    main()
