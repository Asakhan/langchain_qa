"""
batch_submit.py
===============
batch_input.jsonl을 OpenAI에 업로드하고 배치 작업을 제출한다.
실행: python batch_submit.py

출력: batch_job.json  (배치 ID 등 작업 정보 저장)
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR      = Path(__file__).parent
INPUT_FILE    = BASE_DIR / "batch_input.jsonl"
JOB_FILE      = BASE_DIR / "batch_job.json"


def main():
    # ── API 키 확인 ──────────────────────────────
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("오류: .env 파일에 OPENAI_API_KEY가 없습니다.")
        sys.exit(1)

    if not INPUT_FILE.exists():
        print(f"오류: {INPUT_FILE} 없음. 먼저 python batch_prepare.py 를 실행하세요.")
        sys.exit(1)

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    # ── 1단계: 파일 업로드 ───────────────────────
    print("1단계: batch_input.jsonl 업로드 중...")
    with open(INPUT_FILE, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")

    print(f"  업로드 완료: file_id = {uploaded.id}")
    print(f"  파일 크기  : {uploaded.bytes:,} bytes")

    # ── 2단계: 배치 작업 제출 ────────────────────
    print()
    print("2단계: 배치 작업 제출 중...")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": "LangChain QA 실험 — 40문항 × 3회"},
    )

    print(f"  제출 완료: batch_id = {batch.id}")
    print(f"  상태      : {batch.status}")
    print(f"  총 요청 수: {batch.request_counts.total}")

    # ── 작업 정보 저장 ────────────────────────────
    job_info = {
        "batch_id"    : batch.id,
        "file_id"     : uploaded.id,
        "status"      : batch.status,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "total_requests": batch.request_counts.total,
    }
    with open(JOB_FILE, "w", encoding="utf-8") as f:
        json.dump(job_info, f, ensure_ascii=False, indent=2)

    print()
    print(f"작업 정보 저장: {JOB_FILE}")
    print()
    print("=" * 50)
    print("배치 작업이 제출되었습니다.")
    print("처리 완료까지 보통 5분~1시간 소요됩니다.")
    print()
    print("진행 상황 확인:")
    print("  python batch_collect.py --check")
    print()
    print("결과 수집 (완료 후 실행):")
    print("  python batch_collect.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
