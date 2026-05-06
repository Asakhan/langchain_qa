"""
batch_prepare.py
================
OpenAI Batch API 요청 파일 생성
실행: python batch_prepare.py

출력: batch_input.jsonl  (OpenAI에 업로드할 요청 파일)
"""

import csv
import json
import sys
from pathlib import Path

BASE_DIR   = Path(__file__).parent
OUTPUT     = BASE_DIR / "batch_input.jsonl"
RUNS_PER_Q = 3
MODEL      = "gpt-4o-mini"
MAX_TOKENS = 1024
FRAMEWORK  = "LangChain"

# ── 시스템 프롬프트 (langchain_agent.py와 동일) ──────
SYSTEM_PROMPT = """You are an expert Document Question-Answering (Document QA) agent.
Your task is to read the provided document context and answer the given question
accurately, concisely, and in the required JSON format.

# Primary Role
- Read the document provided in the user message.
- Perform calculations if the question requires numeric reasoning.
- Generate a final answer strictly grounded in the document.

# Constraints
- Do NOT use any knowledge outside the provided document context.
- Do NOT fabricate evidence or make assumptions beyond what the document states.
- Your response must be ONLY a valid JSON object — no markdown fences, no extra text.

# Task Types
- single_doc_extraction: Extract facts directly from text. No calculation needed.
- complex_condition_judgment: Summarize conditions/procedures. 2 sentences max.
- single_evidence_numeric: Single arithmetic operation on table values.
- multi_step_calculation: Multi-step calculation. Show each step clearly.

# Output Format (return ONLY this JSON, nothing else)
{
  "question_id":  "<from input>",
  "framework":    "LangChain",
  "dataset":      "<from input>",
  "task_type":    "<from input>",
  "final_answer": "<answer string with units>",
  "evidence":     ["<quote from doc 1>"],
  "calculation":  "<Step 1: A - B = C> or null",
  "confidence":   0.95,
  "is_answered":  true
}

# Rules for Korean Admin QA (실험1·2)
- Answer in KOREAN.
- Use exact text from the document. Do not paraphrase for single_doc_extraction.
- Keep original units (천원, 원, date format).

# Rules for FinQA (실험3·4)
- Answer in ENGLISH.
- single_evidence_numeric: "5829 - 5735 = 94"
- multi_step_calculation: "Step 1: 153.7 - 139.9 = 13.8 / Step 2: 13.8 / 139.9 = 0.09864"
- Round ratios to 5 decimal places.

# Prohibited
- Do NOT output text outside the JSON.
- Do NOT use external knowledge.
- Do NOT list multiple answers in final_answer."""


def load_questions() -> list[dict]:
    path = BASE_DIR / "questions.csv"
    if not path.exists():
        print(f"오류: {path} 파일이 없습니다.")
        sys.exit(1)
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    questions = load_questions()
    count = 0

    with open(OUTPUT, "w", encoding="utf-8") as out:
        for row in questions:
            qid      = row["question_id"]
            dataset  = row["dataset"]
            task     = row["task_type"]
            q_text   = row["question_ko"] if dataset == "Korean_Admin_QA" else row["question_en"]
            document = row["document"]

            user_content = json.dumps({
                "question_id": qid,
                "task_type":   task,
                "dataset":     dataset,
                "question":    q_text,
                "document":    document,
            }, ensure_ascii=False)

            for run_idx in range(1, RUNS_PER_Q + 1):
                custom_id = f"{qid}_LangChain_{run_idx:02d}"

                request = {
                    "custom_id": custom_id,
                    "method":    "POST",
                    "url":       "/v1/chat/completions",
                    "body": {
                        "model":       MODEL,
                        "temperature": 0,
                        "max_tokens":  MAX_TOKENS,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user",   "content": user_content},
                        ],
                    },
                }
                out.write(json.dumps(request, ensure_ascii=False) + "\n")
                count += 1

    print(f"생성 완료: {OUTPUT}")
    print(f"총 요청 수: {count}건 ({len(questions)}문항 × {RUNS_PER_Q}회)")
    print(f"파일 크기: {OUTPUT.stat().st_size / 1024:.1f} KB")
    print()
    print("다음 단계: python batch_submit.py")


if __name__ == "__main__":
    main()
