"""
langchain_agent.py
==================
LangChain Agent 실험 코드
논문: 대화형 문서 QA에서 에이전트 오케스트레이션 구조에 따른 정확도와 운영 비용 비교
담당: 문근영 (제1저자)

[실행 방법]
    python langchain_agent.py

[출력 파일]
    results/results_langchain.jsonl  ← 실험 결과 (run_log_schema 형식)
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool as lc_tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import BaseCallbackHandler

# ── 환경 변수 로드 (.env) ──────────────────────────
load_dotenv()

# ── 경로 설정 ──────────────────────────────────────
BASE_DIR    = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_FILE = RESULTS_DIR / "results_langchain.jsonl"
LOG_DIR = BASE_DIR / "logs"

# ── 공통 Tool API import ──────────────────────────
from tool_api import (
    retrieve_document,
    calculate,
    validate_output,
    get_question_list,
    get_gold_answers,
    make_run_id,
)

# ── 실험 설정 (통제 조건 고정) ──────────────────────
FRAMEWORK    = "LangChain"
MODEL_NAME   = "gemini-2.5-flash"
TEMPERATURE  = 0
MAX_TOKENS   = 1024
MAX_STEPS    = 3
RUNS_PER_Q   = 3
RETRY_LIMIT  = 5
RETRY_DELAY  = 60

# ── API 요청/응답 전문 로거 ─────────────────────────
API_LOG_FILE = LOG_DIR / "api_request_log.jsonl"

class ApiLogger(BaseCallbackHandler):
    """LLM 호출 전문(요청·응답·오류)을 api_request_log.jsonl에 기록한다."""

    def on_llm_start(self, serialized, prompts, **kwargs):
        record = {
            "event"    : "llm_start",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model"    : serialized.get("kwargs", {}).get("model_name", ""),
            "prompts"  : prompts,          # 실제 전송되는 프롬프트 전문
            "kwargs"   : {k: v for k, v in kwargs.items()
                          if k in ("invocation_params", "options")},
        }
        with open(API_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def on_llm_end(self, response, **kwargs):
        usage = {}
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {})
        record = {
            "event"       : "llm_end",
            "timestamp"   : datetime.now(timezone.utc).isoformat(),
            "token_usage" : usage,
            "generations" : [
                [{"text": g.text, "info": g.generation_info}
                 for g in gen_list]
                for gen_list in response.generations
            ],
        }
        with open(API_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def on_llm_error(self, error, **kwargs):
        record = {
            "event"    : "llm_error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error"    : str(error),
            "error_type": type(error).__name__,
        }
        with open(API_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

# ═══════════════════════════════════════════════════
# 1. 시스템 프롬프트 (common_system_prompt.md에서 발췌)
# ═══════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an expert Document Question-Answering (Document QA) agent.
Your task is to read the provided document context and answer the given question
accurately, concisely, and in the required JSON format.

# Primary Role
- Retrieve the most relevant evidence from the document using retrieve_document tool.
- Perform calculations if the question requires numeric reasoning using calculate tool.
- Generate a final answer strictly grounded in the document.
- Generate the final answer directly as a JSON object. Do NOT call validate_output tool.

# Constraints
- Do NOT use any knowledge outside the provided document context.
- Do NOT fabricate evidence or make assumptions beyond what the document states.
- Your FINAL response must be ONLY a valid JSON object — no markdown fences, no extra text.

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
  "evidence":     ["<quote from doc 1>", "<quote from doc 2>"],
  "calculation":  "<Step 1: A - B = C / Step 2: C / D = E>  or null",
  "confidence":   0.95,
  "is_answered":  true
}

# Rules for Korean Admin QA (실험1·2)
- Answer in KOREAN.
- Use exact text from the document. Do not paraphrase for single_doc_extraction.
- For Yes/No questions: start final_answer with "Yes" or "No" then one-sentence reason.
- Keep original units (천원, 원, date format).

# Rules for FinQA (실험3·4)
- Answer in ENGLISH.
- single_evidence_numeric calculation format: "5829 - 5735 = 94"
- multi_step_calculation format: "Step 1: 153.7 - 139.9 = 13.8 / Step 2: 13.8 / 139.9 = 0.09864"
- Round ratios to 5 decimal places.

# Prohibited
- Do NOT output text outside the JSON.
- Do NOT use external knowledge.
- Do NOT list multiple answers in final_answer.
- Do NOT run self-reflection or replanning loops.
"""


# ═══════════════════════════════════════════════════
# 2. Tool 정의 (langchain_core.tools.tool 데코레이터)
# ═══════════════════════════════════════════════════

# run_id를 클로저로 주입하기 위해 팩토리 함수로 생성
def _build_tools(run_id: str):

    @lc_tool
    def retrieve_document_tool(question_id: str) -> str:
        """
        question_id에 해당하는 문서 전체 텍스트와 메타데이터를 반환한다.
        반드시 이 도구를 먼저 호출하여 문서를 가져온 뒤 답변을 생성한다.
        Args:
            question_id: 질문 ID (예: 'Q001')
        """
        result = retrieve_document(question_id, framework=FRAMEWORK, run_id=run_id)
        return json.dumps(result, ensure_ascii=False)

    @lc_tool
    def calculate_tool(expression: str, steps: list[str] | None = None) -> str:
        """
        수식을 안전하게 계산하고 결과를 반환한다.
        단일: expression='5829 - 5735'
        다단계: expression='153.7 - 139.9', steps=['153.7 - 139.9', '#0 / 139.9']
        #N은 N번째 단계(0-indexed) 결과를 참조한다.
        Args:
            expression: 계산할 수식 문자열
            steps: 다단계 수식 리스트 (선택)
        """
        result = calculate(expression, steps=steps, framework=FRAMEWORK, run_id=run_id)
        return json.dumps(result, ensure_ascii=False)

    @lc_tool
    def validate_output_tool(response_json: str) -> str:
        """
        에이전트 최종 응답 JSON 문자열의 출력 스키마를 검증한다.
        최종 답변 생성 후 반드시 이 도구로 검증한다.
        Args:
            response_json: 검증할 JSON 문자열
        """
        try:
            resp = json.loads(response_json)
        except Exception:
            resp = response_json
        result = validate_output(resp, framework=FRAMEWORK, run_id=run_id)
        return json.dumps(result, ensure_ascii=False)

    return [retrieve_document_tool, calculate_tool, validate_output_tool]


# ═══════════════════════════════════════════════════
# 3. 정답 판정 (evaluation_schema 기준)
# ═══════════════════════════════════════════════════

def _normalize(text: str) -> str:
    """정규화: 공백·단위·콤마 제거 후 소문자 변환."""
    t = str(text).strip()
    t = re.sub(r"[,\s]", "", t)           # 콤마·공백 제거
    t = re.sub(r"[%$원천만억]", "", t)     # 단위 제거
    t = t.lower()
    return t


def _judge_success(
    expected: str,
    generated: str,
    answer_type: str,
) -> int:
    """
    evaluation_schema.json의 success_criteria 기준으로 자동 판정한다.
    Returns: 1 (성공) or 0 (실패)
    """
    if not generated or generated.strip() == "":
        return 0

    # ── 수치형 판정 ──────────────────────────
    if answer_type in ("numeric_calculation", "numeric_multi_step"):
        # generated에서 숫자 추출
        nums = re.findall(r"-?\d+\.?\d*", generated.replace(",", ""))
        if not nums:
            return 0
        try:
            exp_val = float(expected)
            # 가장 가까운 숫자로 판정
            for n in nums:
                gen_val = float(n)
                abs_diff = abs(gen_val - exp_val)
                rel_diff = abs_diff / abs(exp_val) if exp_val != 0 else abs_diff
                tol_abs  = 0.5 if abs(exp_val) >= 1 else 0.01
                if abs_diff <= tol_abs or rel_diff <= 0.01:
                    return 1
            return 0
        except ValueError:
            return 0

    # ── 텍스트형 판정 ──────────────────────────
    exp_norm = _normalize(expected)
    gen_norm = _normalize(generated)

    # 포함 관계 또는 완전 일치
    if exp_norm in gen_norm or gen_norm in exp_norm:
        return 1

    # span_with_condition: 핵심 키워드 2개 이상 포함 여부
    if answer_type == "span_with_condition":
        # 2글자 이상 토큰 추출
        keywords = [w for w in re.split(r"\s+|[,()·]", expected) if len(w) >= 2]
        matched  = sum(1 for k in keywords if _normalize(k) in gen_norm)
        if keywords and matched / len(keywords) >= 0.5:
            return 1

    return 0


# ═══════════════════════════════════════════════════
# 4. 단일 실행 함수
# ═══════════════════════════════════════════════════

def run_single(
    question_item: dict,
    run_index: int,
    gold_answers: dict,
    gold_types: dict,
    llm: ChatOpenAI,
) -> dict:
    """
    질문 1건 × 1회 실행 → run_log_schema 딕셔너리 반환.
    """
    qid      = question_item["question_id"]
    run_id   = make_run_id(qid, FRAMEWORK, run_index)
    t_start  = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()

    # ── 도구 생성 ──────────────────────────────
    tools = _build_tools(run_id)

    # ── 에이전트 생성 (매 실행마다 새로 생성 → Memory 비활성화) ──
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    # ── 입력 메시지 구성 ──────────────────────
    user_input = json.dumps({
        "question_id": qid,
        "task_type":   question_item["task_type"],
        "dataset":     question_item["dataset"],
        "question":    question_item["question"],
        "instruction": (
            f"Use retrieve_document_tool('{qid}') to get the document, "
            "then answer the question, and return ONLY the JSON output."
        ),
    }, ensure_ascii=False)

    # ── 에이전트 실행 ──────────────────────────
    input_tokens  = 0
    output_tokens = 0
    tool_calls    = 0
    generated_answer = ""
    error_message    = None
    agent_response   = None

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"callbacks": [ApiLogger()]},
        )
        # ── 응답 추출 ──────────────────────────
        messages = result.get("messages", [])

        # tool_call 횟수 집계
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_calls += len(msg.tool_calls)

        # 토큰 사용량 집계
        # Gemini는 마지막 AIMessage의 usage_metadata에 누적값이 들어있음
        for msg in reversed(messages):
            um = getattr(msg, "usage_metadata", None)
            if um and um.get("input_tokens", 0) > 0:
                input_tokens  = um.get("input_tokens", 0)
                output_tokens = um.get("output_tokens", 0)
                break

        # 마지막 AI 메시지에서 최종 답변 추출
        # gemini-2.5-flash는 content가 리스트로 오는 경우 있음
        final_content = ""
        for msg in reversed(messages):
            if not (hasattr(msg, "content") and msg.content):
                continue
            c = msg.content
            if isinstance(c, str):
                final_content = c
            elif isinstance(c, list):
                # [{"type": "text", "text": "..."}, ...] 구조에서 text만 추출
                parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in c]
                final_content = "".join(parts)
            else:
                final_content = str(c)
            if final_content:
                break

        # JSON 파싱 시도
        cleaned = re.sub(r"```(?:json)?", "", final_content).replace("```", "").strip()
        try:
            agent_response   = json.loads(cleaned)
            generated_answer = agent_response.get("final_answer", "")
        except json.JSONDecodeError:
            # JSON 파싱 실패 시 텍스트에서 final_answer 추출 시도
            m = re.search(r'"final_answer"\s*:\s*"([^"]+)"', cleaned)
            generated_answer = m.group(1) if m else cleaned[:200]
            agent_response   = {"raw": cleaned}

    except Exception as exc:
        error_message = traceback.format_exc()
        print(f"    ⚠ 오류: {str(exc)[:80]}")

    # ── 소요 시간 ──────────────────────────────
    exec_time = round(time.perf_counter() - t_start, 3)
    total_tokens = input_tokens + output_tokens

    # ── 정답 판정 ──────────────────────────────
    expected     = gold_answers.get(qid, "")
    answer_type  = gold_types.get(qid, "span_extraction")
    success      = _judge_success(expected, generated_answer, answer_type)

    # ── 로그 레코드 구성 ──────────────────────
    log = {
        "run_id"            : run_id,
        "question_id"       : qid,
        "framework"         : FRAMEWORK,
        "dataset"           : question_item["dataset"],
        "task_type"         : question_item["task_type"],
        "run_index"         : run_index,
        "expected_answer"   : expected,
        "generated_answer"  : generated_answer,
        "success"           : success,
        "input_tokens"      : input_tokens,
        "output_tokens"     : output_tokens,
        "total_tokens"      : total_tokens,
        "execution_time_sec": exec_time,
        "tool_calls"        : tool_calls,
        "timestamp"         : timestamp,
        "agent_response"    : agent_response,
        "error_message"     : error_message,
        "manual_review"     : None,
    }
    return log


# ═══════════════════════════════════════════════════
# 5. 메인 실험 루프
# ═══════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("LangChain Agent 실험 시작")
    print("=" * 60)

    # ── API 키 확인 ──────────────────────────────
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        raise ValueError(
            ".env 파일에 GOOGLE_API_KEY가 설정되어 있지 않습니다.\n"
            "SETUP_GUIDE.md의 STEP 2를 참고하세요."
        )

    api_logger = ApiLogger()

    os.environ["GOOGLE_API_KEY"] = api_key   # ← 환경변수로 직접 설정

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,   # ← Gemini는 max_tokens 대신 max_output_tokens
        callbacks=[api_logger],
    )

    # ── 데이터 로드 ──────────────────────────────
    questions   = get_question_list()
    gold_ans    = get_gold_answers()

    # answer_type 매핑 로드
    import csv
    ga_path = BASE_DIR / "gold_answers.csv"
    gold_types: dict[str, str] = {}
    with open(ga_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gold_types[row["question_id"]] = row["answer_type"]

    total_runs = len(questions) * RUNS_PER_Q
    print(f"총 {len(questions)}문항 × {RUNS_PER_Q}회 반복 = {total_runs}회 실행")
    print(f"결과 저장: {OUTPUT_FILE}")
    print()

    # ── 이미 완료된 run_id 확인 (재시작 지원) ──────
    # success=1 인 것만 완료로 인정. 오류/실패는 재실행.
    completed_run_ids: set[str] = set()
    failed_run_ids:    set[str] = set()

    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if rec.get("success") == 1:
                        completed_run_ids.add(rec["run_id"])
                    else:
                        failed_run_ids.add(rec["run_id"])
                except Exception:
                    pass

        # 실패 run_id는 결과 파일에서 제거하고 재실행
        if failed_run_ids:
            all_records = []
            with open(OUTPUT_FILE, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        if rec.get("run_id") not in failed_run_ids:
                            all_records.append(line)
                    except Exception:
                        pass
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.writelines(all_records)
            print(f"실패 기록 제거 후 재실행 대상: {len(failed_run_ids)}건")

        if completed_run_ids:
            print(f"이미 성공한 실행 {len(completed_run_ids)}건 → 건너뜀")

    # ── 실험 루프 ────────────────────────────────
    run_count  = 0
    success_count = 0

    for q in questions:
        qid = q["question_id"]
        for run_idx in range(1, RUNS_PER_Q + 1):
            run_id = make_run_id(qid, FRAMEWORK, run_idx)

            # 성공한 실행만 건너뜀. 실패/오류는 재실행.
            if run_id in completed_run_ids:
                run_count += 1
                continue

            print(f"[{run_id}] 실행 중...", end=" ", flush=True)

            # ── 재시도 루프 ────────────────────
            log = None
            for attempt in range(RETRY_LIMIT + 1):
                try:
                    log = run_single(q, run_idx, gold_ans, gold_types, llm)
                    break
                except Exception as exc:
                    err_msg = str(exc)
                    if attempt < RETRY_LIMIT:
                        print(f"\n  재시도 {attempt+1}/{RETRY_LIMIT} ({RETRY_DELAY}초 대기)...", end=" ")
                        time.sleep(RETRY_DELAY)
                    else:
                        # 최종 실패 — 오류 로그 기록
                        log = {
                            "run_id"            : run_id,
                            "question_id"       : qid,
                            "framework"         : FRAMEWORK,
                            "dataset"           : q["dataset"],
                            "task_type"         : q["task_type"],
                            "run_index"         : run_idx,
                            "expected_answer"   : gold_ans.get(qid, ""),
                            "generated_answer"  : "",
                            "success"           : 0,
                            "input_tokens"      : 0,
                            "output_tokens"     : 0,
                            "total_tokens"      : 0,
                            "execution_time_sec": 0.0,
                            "tool_calls"        : 0,
                            "timestamp"         : datetime.now(timezone.utc).isoformat(),
                            "agent_response"    : None,
                            "error_message"     : err_msg,
                            "manual_review"     : None,
                        }

            # ── 결과 기록 ──────────────────────
            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False) + "\n")

            run_count    += 1
            success_count += log["success"]
            status_icon   = "✓" if log["success"] == 1 else "✗"

            print(
                f"{status_icon} "
                f"({log['execution_time_sec']:.1f}초, "
                f"{log['total_tokens']}tokens, "
                f"success={log['success']})"
            )

            # API 레이트 리밋 방지 — FinQA 구간은 토큰이 크므로 더 길게 대기
            if q["dataset"] == "FinQA":
                time.sleep(8)
            else:
                time.sleep(2)

    # ── 최종 요약 ────────────────────────────────
    print()
    print("=" * 60)
    print("실험 완료")
    print("=" * 60)
    _print_summary()


def _print_summary():
    """완료된 결과 파일을 읽어 요약 통계를 출력한다."""
    if not OUTPUT_FILE.exists():
        return

    records = []
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except Exception:
                pass

    if not records:
        return

    total      = len(records)
    success    = sum(r["success"] for r in records)
    tsr        = success / total if total else 0
    avg_tok    = sum(r["total_tokens"] for r in records) / total if total else 0
    avg_time   = sum(r["execution_time_sec"] for r in records) / total if total else 0
    tok_per_s  = sum(r["total_tokens"] for r in records) / success if success else float("inf")

    print(f"총 실행       : {total}건")
    print(f"성공 (TSR)    : {success}/{total} = {tsr:.4f} ({tsr*100:.1f}%)")
    print(f"평균 토큰     : {avg_tok:.0f} tokens/query")
    print(f"평균 실행시간 : {avg_time:.2f} sec/query")
    print(f"Tokens/Success: {tok_per_s:.0f}")
    print()

    # 과업 유형별 TSR
    from collections import defaultdict
    task_stats: dict[str, list] = defaultdict(list)
    for r in records:
        task_stats[r["task_type"]].append(r["success"])

    print("과업 유형별 TSR:")
    for task, results in sorted(task_stats.items()):
        t = sum(results) / len(results)
        print(f"  {task:35s}: {t:.3f} ({sum(results)}/{len(results)})")

    print()
    print(f"결과 파일: {OUTPUT_FILE}")


# ═══════════════════════════════════════════════════
# 6. 단독 요약 출력 (실험 완료 후 재확인용)
# ═══════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--summary":
        print("=== LangChain 실험 결과 요약 ===")
        _print_summary()
    else:
        main()
