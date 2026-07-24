from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eval_products_sparse"
MODES = ["raw_session", "memory_only", "mem_session", "session_via_mem"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = {
        "locomo": _locomo(),
        "halumem": _halumem(),
        "story": _story(),
    }
    (OUT / "manifest.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "SCOREBOARD.md").write_text(_markdown(catalog), encoding="utf-8")
    print(json.dumps({"wrote": str(OUT), "datasets": list(catalog)}, ensure_ascii=False))


def _score(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _bm25(job: str, mode: str) -> dict | None:
    return _score(
        ROOT
        / "outputs"
        / "bm25_eval"
        / job
        / mode
        / "claude-opus-4-7"
        / job
        / "score_summary_answerhistory.json"
    )


def _run_dir(job: str, mode: str) -> str:
    return f"outputs/bm25_eval/{job}/{mode}/claude-opus-4-7/{job}"


def _locomo() -> dict:
    return {
        "dataset": "LoCoMo",
        "retrieval": "sparse_bm25",
        "add_snapshots": {
            "conv1": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv1",
            "conv2": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv2",
        },
        "qa": {
            "conv1": {mode: {"score": _bm25("locomo_conv1", mode), "run_dir": _run_dir("locomo_conv1", mode)} for mode in MODES},
            "conv2": {mode: {"score": _bm25("locomo_conv2", mode), "run_dir": _run_dir("locomo_conv2", mode)} for mode in MODES},
        },
    }


def _halumem() -> dict:
    return {
        "dataset": "HaluMem-Medium",
        "retrieval": "sparse_bm25",
        "users": {
            "user0": {
                "add_snapshot": "outputs/halumem_user0/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user0_2f1f897e",
                "qa": {
                    mode: {"score": _bm25("halumem_user0", mode), "run_dir": _run_dir("halumem_user0", mode)}
                    for mode in MODES
                },
            },
            "user1": {
                "add_snapshot": "outputs/halumem_user1/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user1_8ece194a",
                "qa": {
                    mode: {"score": _bm25("halumem_user1", mode), "run_dir": _run_dir("halumem_user1", mode)}
                    for mode in MODES
                },
            },
        },
    }


def _story() -> dict:
    traces = ["trace1", "trace3", "trace5", "trace6"]
    out = {
        "dataset": "story_qa",
        "retrieval": "sparse_bm25",
        "answer_mode": "natural_language_no_options",
        "add_snapshots": {},
        "qa": {},
        "notes": "Questions strip A-F options; answer model outputs NL; LLM judge vs answer_text.",
    }
    for tr in traces:
        job = f"story_{tr}_nl"
        out["add_snapshots"][tr] = f"outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_{tr}"
        out["qa"][tr] = {
            mode: {"score": _bm25(job, mode), "run_dir": _run_dir(job, mode)} for mode in MODES
        }
    return out


def _fmt(score: dict | None) -> str:
    if not score:
        return "—"
    return f"{score['llm_accuracy'] * 100:.1f}% (n={score['count']})"


def _micro(scores: list[dict | None]) -> str:
    vals = [s for s in scores if s and s.get("count")]
    if not vals:
        return "—"
    total = sum(s["count"] for s in vals)
    if total <= 0:
        return "—"
    acc = sum(s["llm_accuracy"] * s["count"] for s in vals) / total
    return f"{acc * 100:.1f}% (n={total})"


def _markdown(catalog: dict) -> str:
    lines = [
        "# 三数据集 Sparse(BM25) 写入 + 检索测评产物",
        "",
        "仅保留 BM25 sparse 四模式。原始目录：`outputs/bm25_eval/`。索引：`manifest.json`。",
        "",
        "## LoCoMo",
        "",
        f"- Add: `{catalog['locomo']['add_snapshots']['conv1']}`",
        f"- Add: `{catalog['locomo']['add_snapshots']['conv2']}`",
        "",
        "| mode | conv1 | conv2 | micro |",
        "|------|-------|-------|-------|",
    ]
    for mode in MODES:
        c1 = catalog["locomo"]["qa"]["conv1"][mode]["score"]
        c2 = catalog["locomo"]["qa"]["conv2"][mode]["score"]
        lines.append(f"| {mode} | {_fmt(c1)} | {_fmt(c2)} | {_micro([c1, c2])} |")

    lines += ["", "## HaluMem", ""]
    for user, payload in catalog["halumem"]["users"].items():
        lines += [
            f"### {user}",
            "",
            f"- Add: `{payload['add_snapshot']}`",
            "",
            "| mode | BM25 |",
            "|------|------|",
        ]
        for mode in MODES:
            lines.append(f"| {mode} | {_fmt(payload['qa'][mode]['score'])} |")
        lines.append("")
    # HaluMem micro across users
    lines += ["### HaluMem micro (user0+user1)", "", "| mode | micro |", "|------|-------|"]
    for mode in MODES:
        vals = [catalog["halumem"]["users"][u]["qa"][mode]["score"] for u in ["user0", "user1"]]
        lines.append(f"| {mode} | {_micro(vals)} |")

    lines += [
        "",
        "## Story（NL，去选项）",
        "",
        "| mode | t1 | t3 | t5 | t6 | micro |",
        "|------|----|----|----|----|-------|",
    ]
    for mode in MODES:
        vals = [catalog["story"]["qa"][tr][mode]["score"] for tr in ["trace1", "trace3", "trace5", "trace6"]]
        lines.append("| " + " | ".join([mode] + [_fmt(v) for v in vals] + [_micro(vals)]) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
