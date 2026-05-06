"""
batch_collect.py
================
배치 작업 상태 확인 및 결과 수집·변환
실행:
  python batch_collect.py --check   # 상태만 확인
  python batch_collect.py           # 완료 시 결과 수집

출력: results/results_langchain.jsonl  (run_log_schema 형식)
"""

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR     = Path(__file__).parent
JOB_FILE     = BASE_DIR / "batch_job.json"
RESULTS_DIR  = BASE_DIR / "results"
OUTPUT_FILE  = RESULTS_DIR / "results_langchain.jsonl"
RESULTS_DIR.mkdir(exist_ok=True)

FRAMEWORK = "LangChain"


# ── 정답 판정 (langchain_agent.py와 동일) ────────────

def _normalize(text: str) -> str:
    t = str(text).strip()
    t = re.sub(r"[,\s]", "", t)
    t = re.sub(r"[%$원천만억]", "", t)
    return t.lower()


def _judge_success(expected: str, generated: str, answer_type: str) -> int:
    if not generated or generated.strip() == "":
        return 0

    if answer_type in ("numeric_calculation", "numeric_multi_step"):
        nums = re.findall(r"-?\d+\.?\d*", generated.replace(",", ""))
        if not nums:
            return 0
        try:
            exp_val = float(expected)
            for n in nums:
                gen_val  = float(n)
                abs_diff = abs(gen_val - exp_val)
                rel_diff = abs_diff / abs(exp_val) if exp_val != 0 else abs_diff
                tol_abs  = 0.5 if abs(exp_val) >= 1 else 0.01
                if abs_diff <= tol_abs or rel_diff <= 0.01:
                    return 1
            return 0
        except ValueError:
            return 0

    exp_norm = _normalize(expected)
    gen_norm = _normalize(generated)
    if exp_norm in gen_norm or gen_norm in exp_norm:
        return 1

    if answer_type == "span_with_condition":
        keywords = [w for w in re.split(r"\s+|[,()·]", expected) if len(w) >= 2]
        matched  = sum(1 for k in keywords if _normalize(k) in gen_norm)
        if keywords and matched / len(keywords) >= 0.5:
            return 1

    return 0


def load_gold() -> tuple[dict, dict]:
    """gold_answers.csv → (정답 딕셔너리, 유형 딕셔너리)"""
    ga_path = BASE_DIR / "gold_answers.csv"
    gold_ans, gold_types = {}, {}
    with open(ga_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gold_ans[row["question_id"]]   = row["expected_answer"]
            gold_types[row["question_id"]] = row["answer_type"]
    return gold_ans, gold_types


def load_questions() -> dict[str, dict]:
    """questions.csv → {question_id: row} 딕셔너리"""
    q_path = BASE_DIR / "questions.csv"
    result = {}
    with open(q_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            result[row["question_id"]] = row
    return result


def check_status(client, batch_id: str):
    """배치 상태를 출력하고 반환한다."""
    batch = client.batches.retrieve(batch_id)
    rc    = batch.request_counts

    print(f"배치 ID  : {batch_id}")
    print(f"상태     : {batch.status}")
    print(f"요청 현황: 전체 {rc.total} / 완료 {rc.completed} / 실패 {rc.failed}")

    if batch.status == "completed":
        print(f"출력 파일: {batch.output_file_id}")
    elif batch.status == "failed":
        print(f"오류: {batch.errors}")

    return batch


def collect_results(client, batch):
    """결과를 다운로드하여 run_log_schema 형식으로 변환·저장한다."""
    print()
    print("결과 다운로드 중...")

    content = client.files.content(batch.output_file_id)
    raw_lines = content.text.strip().split("\n")
    print(f"  수신 레코드: {len(raw_lines)}건")

    gold_ans, gold_types = load_gold()
    questions = load_questions()

    # custom_id → 결과 매핑
    results_map: dict[str, dict] = {}
    for line in raw_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        results_map[rec["custom_id"]] = rec

    # run_log_schema 변환
    logs = []
    for custom_id, rec in sorted(results_map.items()):
        # custom_id 형식: Q001_LangChain_01
        parts      = custom_id.split("_")
        qid        = parts[0]
        run_index  = int(parts[-1])

        q_row      = questions.get(qid, {})
        dataset    = q_row.get("dataset", "")
        task_type  = q_row.get("task_type", "")
        expected   = gold_ans.get(qid, "")
        atype      = gold_types.get(qid, "span_extraction")

        # API 응답 파싱
        generated_answer = ""
        agent_response   = None
        input_tokens     = 0
        output_tokens    = 0
        error_message    = None

        if rec.get("error"):
            error_message = str(rec["error"])
        else:
            choice = rec.get("response", {}).get("body", {}) \
                        .get("choices", [{}])[0]
            raw_content = choice.get("message", {}).get("content", "")

            # 토큰 사용량
            usage        = rec.get("response", {}).get("body", {}).get("usage", {})
            input_tokens  = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)

            # JSON 파싱
            cleaned = re.sub(r"```(?:json)?", "", raw_content).replace("```", "").strip()
            try:
                agent_response   = json.loads(cleaned)
                generated_answer = agent_response.get("final_answer", "")
            except json.JSONDecodeError:
                m = re.search(r'"final_answer"\s*:\s*"([^"]+)"', cleaned)
                generated_answer = m.group(1) if m else cleaned[:200]
                agent_response   = {"raw": cleaned}

        total_tokens = input_tokens + output_tokens
        success      = _judge_success(expected, generated_answer, atype)

        logs.append({
            "run_id"            : custom_id,
            "question_id"       : qid,
            "framework"         : FRAMEWORK,
            "dataset"           : dataset,
            "task_type"         : task_type,
            "run_index"         : run_index,
            "expected_answer"   : expected,
            "generated_answer"  : generated_answer,
            "success"           : success,
            "input_tokens"      : input_tokens,
            "output_tokens"     : output_tokens,
            "total_tokens"      : total_tokens,
            "execution_time_sec": 0.0,   # Batch API는 실행 시간 미제공
            "tool_calls"        : 0,
            "timestamp"         : datetime.now(timezone.utc).isoformat(),
            "agent_response"    : agent_response,
            "error_message"     : error_message,
            "manual_review"     : None,
        })

    # 저장
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for log in logs:
            f.write(json.dumps(log, ensure_ascii=False) + "\n")

    # 요약 출력
    total   = len(logs)
    success = sum(r["success"] for r in logs)
    tsr     = success / total if total else 0
    avg_tok = sum(r["total_tokens"] for r in logs) / total if total else 0

    print()
    print("=" * 50)
    print(f"저장 완료: {OUTPUT_FILE}")
    print(f"총 실행  : {total}건")
    print(f"TSR      : {success}/{total} = {tsr:.1%}")
    print(f"평균 토큰: {avg_tok:.0f} tokens/query")
    print("=" * 50)


def main():
    check_only = "--check" in sys.argv

    # ── API 키 확인 ──────────────────────────────
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("오류: .env 파일에 OPENAI_API_KEY가 없습니다.")
        sys.exit(1)

    if not JOB_FILE.exists():
        print(f"오류: {JOB_FILE} 없음. 먼저 python batch_submit.py 를 실행하세요.")
        sys.exit(1)

    with open(JOB_FILE, encoding="utf-8") as f:
        job_info = json.load(f)

    batch_id = job_info["batch_id"]

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    batch = check_status(client, batch_id)

    if check_only:
        return

    if batch.status != "completed":
        print()
        print(f"아직 완료되지 않았습니다 (현재 상태: {batch.status})")
        print("완료 후 다시 실행하세요: python batch_collect.py")
        return

    collect_results(client, batch)


if __name__ == "__main__":
    main()
