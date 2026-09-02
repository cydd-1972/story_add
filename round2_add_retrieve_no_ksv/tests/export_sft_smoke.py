from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


with tempfile.TemporaryDirectory() as temporary:
    temporary = Path(temporary)
    run_dir = temporary / "runs" / "novel_1"
    run_dir.mkdir(parents=True)
    source = temporary / "conversation.json"
    source.write_text("{}\n", encoding="utf-8")
    prompt = ROOT / "prompts" / "no_ksv" / "prompt.txt"
    import hashlib

    manifest = {
        "format_version": "round2_no_ksv_add_v1",
        "job_id": "novel_1",
        "dataset": "interactive_novel_sft",
        "conversation_id": "novel_1",
        "input_file": str(source),
        "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
        "model": "test-model",
        "status": "completed",
        "unit_count": 1,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    trace = [{
        "unit_id": "S1",
        "writer_input": {
            "dataset_context": "Interactive-fiction transcript.",
            "speaker_semantics": {"speakerA": "player-side input", "speakerB": "narrative engine"},
            "history_turns": [],
            "current_turn": {"messages": [{"source_id": "T1:B1", "speaker": "speakerB", "text": "帕兹是记者。"}]},
            "retrieved_memory_by_bucket": {},
        },
        "writer_facts": [{
            "bucket_type": "profile",
            "subject_key": "帕兹",
            "predicate_key": "identity.occupation",
            "text": "帕兹是记者。",
            "source_ids": ["T1:B1"],
        }],
        "errors": [],
    }]
    (run_dir / "retrieved_memory_content.json").write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    output = temporary / "sft"
    subprocess.run([
        sys.executable, str(ROOT / "export_sft.py"),
        "--run-root", str(temporary / "runs"),
        "--output-root", str(output),
        "--validation-jobs", "novel_1",
    ], check=True)
    row = json.loads((output / "validation.jsonl").read_text(encoding="utf-8"))
    target = json.loads(row["messages"][2]["content"])
    assert set(target["facts"][0]) == {"bucket_type", "subject_key", "predicate_key", "text", "source_ids"}
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8"))["facts"] == 1

print("ok")
