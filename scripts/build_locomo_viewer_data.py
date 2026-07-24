from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "test_data" / "locomo_refined.json"
OUTPUT = ROOT / "web" / "locomo_viewer" / "data.json"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "can", "that", "this", "these", "those", "it", "its", "they", "them", "their", "there",
    "here", "what", "when", "where", "which", "who", "whom", "why", "how", "did", "does",
    "about", "into", "over", "after", "before", "during", "between", "any", "some", "all",
    "both", "each", "other", "than", "then", "also", "just", "like", "she", "he", "her",
    "his", "him", "my", "your", "our", "you", "me", "i", "we", "not", "no", "yes", "too",
    "very", "much", "many", "more", "most", "such", "only", "own", "same", "so", "if",
    "because", "while", "though", "even", "still", "yet", "already", "would", "likely",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def score_keyword(keyword: str, source: str) -> int:
    lower = keyword.lower()
    score = min(len(keyword), 12)
    if source == "answer":
        score += 20
    if any(char.isdigit() for char in keyword):
        score += 8
    if " " in keyword:
        score += 10
    if keyword[:1].isupper():
        score += 4
    return score


def extract_keywords(question: str, answers: list[str]) -> list[str]:
    answer_text = " ".join(str(answer) for answer in answers)
    question_text = question
    ranked: list[tuple[int, str]] = []
    seen: set[str] = set()

    def collect(text: str, source: str) -> None:
        for match in re.finditer(r'"([^"]+)"|\'([^\']+)\'', text):
            phrase = normalize(match.group(1) or match.group(2) or "")
            if len(phrase) >= 3:
                key = phrase.lower()
                if key not in seen:
                    seen.add(key)
                    ranked.append((score_keyword(phrase, source), phrase))

        for answer in answers if source == "answer" else []:
            answer_value = normalize(str(answer))
            if ";" in answer_value:
                for part in answer_value.split(";"):
                    part = normalize(part)
                    if len(part) >= 4:
                        key = part.lower()
                        if key not in seen:
                            seen.add(key)
                            ranked.append((score_keyword(part, "answer"), part))

        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", text)
        for token in tokens:
            cleaned = token.strip(".,!?;:'\"()[]")
            key = cleaned.lower()
            if not cleaned or key in seen or key in STOPWORDS:
                continue
            if len(cleaned) < 3 and not cleaned.isdigit():
                continue
            seen.add(key)
            ranked.append((score_keyword(cleaned, source), cleaned))

    collect(answer_text, "answer")
    collect(question_text, "question")

    ranked.sort(key=lambda item: (-item[0], -len(item[1]), item[1].lower()))
    return [keyword for _, keyword in ranked]


def top_keywords(keywords: list[str], limit: int = 8) -> list[str]:
    return keywords[:limit]


def session_indices(conversation: dict) -> list[int]:
    return sorted(
        int(key.split("_")[1])
        for key in conversation
        if key.startswith("session_") and key[8:].isdigit()
    )


def build_conversation(row: dict) -> dict:
    conversation = row["conversation"]
    speaker_a = conversation.get("speaker_a", "speaker_a")
    speaker_b = conversation.get("speaker_b", "speaker_b")
    sessions = []

    for session_index in session_indices(conversation):
        session_key = f"session_{session_index}"
        messages = []
        for message in conversation.get(session_key, []):
            dia_id = str(message.get("dia_id") or "")
            text = str(message.get("text", ""))
            messages.append(
                {
                    "dia_id": dia_id,
                    "speaker": str(message.get("speaker", "")),
                    "text": text,
                }
            )
        sessions.append(
            {
                "session_index": session_index,
                "date_time": conversation.get(f"session_{session_index}_date_time"),
                "messages": messages,
            }
        )

    qa_items = []
    evidence_keywords: dict[str, list[str]] = {}

    for index, item in enumerate(row.get("qa", []), start=1):
        question = str(item.get("question", ""))
        answers = [str(answer) for answer in item.get("answer", [])]
        evidence = [str(value) for value in item.get("evidence", [])]
        keywords = extract_keywords(question, answers)
        qa_items.append(
            {
                "id": index,
                "question": question,
                "answers": answers,
                "evidence": evidence,
                "category": item.get("category"),
                "keywords": top_keywords(keywords, limit=8),
            }
        )
        for evidence_id in evidence:
            bucket = evidence_keywords.setdefault(evidence_id, [])
            for keyword in top_keywords(keywords, limit=8):
                if keyword.lower() not in {existing.lower() for existing in bucket}:
                    bucket.append(keyword)

    for evidence_id, keywords in list(evidence_keywords.items()):
        evidence_keywords[evidence_id] = top_keywords(keywords, limit=8)

    return {
        "conversation_id": str(row.get("sample_id", "")),
        "speaker_a": speaker_a,
        "speaker_b": speaker_b,
        "sessions": sessions,
        "qa": qa_items,
        "evidence_keywords": evidence_keywords,
        "stats": {
            "session_count": len(sessions),
            "message_count": sum(len(session["messages"]) for session in sessions),
            "qa_count": len(qa_items),
        },
    }


def main() -> None:
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    payload = {
        "title": "LoCoMo Viewer — First Two Conversations",
        "conversations": [build_conversation(rows[0]), build_conversation(rows[1])],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
