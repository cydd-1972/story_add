from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "eval_products"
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


def _locomo() -> dict:
    add = {
        "conv1": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv1",
        "conv2": "outputs/benchmark_readd_mem30_session30/claude-opus-4-7/locomo_refined_conv2",
    }
    dense = {}
    sparse = {}
    for conv, job in [("conv1", "locomo_conv1"), ("conv2", "locomo_conv2")]:
        dense[conv] = {
            mode: _score(
                ROOT
                / "outputs"
                / "locomo_dense_4mode"
                / job
                / mode
                / "claude-opus-4-7"
                / job
                / "score_summary_answerhistory.json"
            )
            for mode in MODES
        }
        sparse[conv] = {
            mode: _score(
                ROOT
                / "outputs"
                / "bm25_eval"
                / job
                / mode
                / "claude-opus-4-7"
                / job
                / "score_summary_answerhistory.json"
            )
            for mode in MODES
        }
    return {
        "dataset": "LoCoMo",
        "add_snapshots": add,
        "dense_4mode": dense,
        "sparse_bm25_4mode": sparse,
        "notes": "Add reused from benchmark_readd_mem30_session30; dense/sparse QA are 4 retrieval modes.",
    }


def _halumem() -> dict:
    users = {
        "user0": {
            "add": "outputs/halumem_user0/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user0_2f1f897e",
            "dense_root": "outputs/halumem_user0",
            "tag": "HaluMem-Medium_user0_2f1f897e",
            "bm25_job": "halumem_user0",
        },
        "user1": {
            "add": "outputs/halumem_user1/_shared_bucket_add/claude-opus-4-7/HaluMem-Medium_user1_8ece194a",
            "dense_root": "outputs/halumem_user1",
            "tag": "HaluMem-Medium_user1_8ece194a",
            "bm25_job": "halumem_user1",
        },
    }
    out = {"dataset": "HaluMem-Medium", "users": {}}
    for name, meta in users.items():
        dense = {
            mode: _score(
                ROOT / meta["dense_root"] / mode / "claude-opus-4-7" / meta["tag"] / "score_summary_answerhistory.json"
            )
            for mode in MODES
        }
        sparse = {
            mode: _score(
                ROOT
                / "outputs"
                / "bm25_eval"
                / meta["bm25_job"]
                / mode
                / "claude-opus-4-7"
                / meta["bm25_job"]
                / "score_summary_answerhistory.json"
            )
            for mode in MODES
        }
        out["users"][name] = {
            "add_snapshot": meta["add"],
            "dense_4mode": dense,
            "sparse_bm25_4mode": sparse,
        }
    return out


def _story() -> dict:
    traces = ["trace1", "trace3", "trace5", "trace6"]
    out = {
        "dataset": "story_qa",
        "add_snapshots": {},
        "dense_mcq_4mode": {},
        "sparse_bm25_nl_4mode": {},
        "notes": "Dense uses MCQ questions; sparse NL strips options and answers in natural language.",
    }
    for tr in traces:
        out["add_snapshots"][tr] = f"outputs/story_full/_shared_bucket_add/claude-opus-4-7/story_qa_{tr}"
        out["dense_mcq_4mode"][tr] = {
            mode: _score(
                ROOT
                / "outputs"
                / "story_full"
                / mode
                / "claude-opus-4-7"
                / f"story_qa_{tr}"
                / "score_summary_answerhistory.json"
            )
            for mode in MODES
        }
        job = f"story_{tr}_nl"
        out["sparse_bm25_nl_4mode"][tr] = {
            mode: _score(
                ROOT
                / "outputs"
                / "bm25_eval"
                / job
                / mode
                / "claude-opus-4-7"
                / job
                / "score_summary_answerhistory.json"
            )
            for mode in MODES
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
        "# 三数据集写入 + 检索测评产物",
        "",
        "统一产物索引见 `manifest.json`。每种模式目录内含：`add_snapshot.json`、`search_results*.json`、`evaluation_metrics_answerhistory.json`、`score_summary_answerhistory.json`、`run_timings.json`、`checkpoint.json`、`llm_trace.jsonl`。",
        "",
        "## LoCoMo",
        "",
        f"- Add: `{catalog['locomo']['add_snapshots']['conv1']}` / `{catalog['locomo']['add_snapshots']['conv2']}`",
        "",
        "### Dense 4-mode",
        "",
        "| mode | conv1 | conv2 | micro |",
        "|------|-------|-------|-------|",
    ]
    for mode in MODES:
        c1 = catalog["locomo"]["dense_4mode"]["conv1"].get(mode)
        c2 = catalog["locomo"]["dense_4mode"]["conv2"].get(mode)
        lines.append(f"| {mode} | {_fmt(c1)} | {_fmt(c2)} | {_micro([c1, c2])} |")
    lines += [
        "",
        "### Sparse BM25 4-mode",
        "",
        "| mode | conv1 | conv2 | micro |",
        "|------|-------|-------|-------|",
    ]
    for mode in MODES:
        c1 = catalog["locomo"]["sparse_bm25_4mode"]["conv1"].get(mode)
        c2 = catalog["locomo"]["sparse_bm25_4mode"]["conv2"].get(mode)
        lines.append(f"| {mode} | {_fmt(c1)} | {_fmt(c2)} | {_micro([c1, c2])} |")

    lines += ["", "## HaluMem", ""]
    for user, payload in catalog["halumem"]["users"].items():
        lines += [
            f"### {user}",
            "",
            f"- Add: `{payload['add_snapshot']}`",
            "",
            "| mode | dense | BM25 |",
            "|------|-------|------|",
        ]
        for mode in MODES:
            lines.append(
                f"| {mode} | {_fmt(payload['dense_4mode'].get(mode))} | {_fmt(payload['sparse_bm25_4mode'].get(mode))} |"
            )
        lines.append("")

    lines += [
        "## Story",
        "",
        "- Dense = MCQ；Sparse BM25 = 去选项自然语言作答 + LLM Judge",
        "",
        "### Dense MCQ",
        "",
        "| mode | t1 | t3 | t5 | t6 | micro |",
        "|------|----|----|----|----|-------|",
    ]
    for mode in MODES:
        vals = [catalog["story"]["dense_mcq_4mode"][tr].get(mode) for tr in ["trace1", "trace3", "trace5", "trace6"]]
        lines.append(
            "| "
            + " | ".join([mode] + [_fmt(v) for v in vals] + [_micro(vals)])
            + " |"
        )
    lines += [
        "",
        "### Sparse BM25 NL",
        "",
        "| mode | t1 | t3 | t5 | t6 | micro |",
        "|------|----|----|----|----|-------|",
    ]
    for mode in MODES:
        vals = [
            catalog["story"]["sparse_bm25_nl_4mode"][tr].get(mode) for tr in ["trace1", "trace3", "trace5", "trace6"]
        ]
        lines.append(
            "| "
            + " | ".join([mode] + [_fmt(v) for v in vals] + [_micro(vals)])
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
