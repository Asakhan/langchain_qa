"""
batch_watch.py
==============
배치 작업 진행 상황을 주기적으로 확인하여 터미널에 표시한다.
완료되면 자동으로 결과를 수집한다.

실행: python batch_watch.py
종료: Ctrl+C
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR  = Path(__file__).parent
JOB_FILE  = BASE_DIR / "batch_job.json"

CHECK_INTERVAL = 30   # 상태 확인 주기 (초)


# ── 터미널 색상 ──────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    GRAY   = "\033[90m"
    BLUE   = "\033[94m"


def colored(text, *styles):
    return "".join(styles) + text + C.RESET


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def progress_bar(completed, total, width=30):
    if total == 0:
        return "[" + "-" * width + "]   0%"
    filled = int(width * completed / total)
    bar    = "█" * filled + "░" * (width - filled)
    pct    = completed / total * 100
    return f"[{bar}] {pct:5.1f}%"


def elapsed_str(start_ts: str) -> str:
    try:
        start = datetime.fromisoformat(start_ts)
        now   = datetime.now(timezone.utc)
        secs  = int((now - start).total_seconds())
        m, s  = divmod(secs, 60)
        h, m  = divmod(m, 60)
        if h:
            return f"{h}시간 {m}분 {s}초"
        elif m:
            return f"{m}분 {s}초"
        else:
            return f"{s}초"
    except Exception:
        return "-"


def print_header():
    print()
    print(colored("=" * 58, C.BOLD, C.CYAN))
    print(colored("  OpenAI Batch API 진행 모니터", C.BOLD, C.CYAN))
    print(colored("  LangChain QA 실험 — 40문항 × 3회 = 120건", C.GRAY))
    print(colored("=" * 58, C.BOLD, C.CYAN))
    print()


def print_status(batch, job_info: dict, check_count: int):
    rc         = batch.request_counts
    total      = rc.total
    completed  = rc.completed
    failed     = rc.failed
    pending    = total - completed - failed
    status     = batch.status
    elapsed    = elapsed_str(job_info.get("submitted_at", ""))

    # 상태별 색상
    if status == "completed":
        status_colored = colored(f"● {status}", C.BOLD, C.GREEN)
    elif status in ("failed", "expired", "cancelled"):
        status_colored = colored(f"● {status}", C.BOLD, C.RED)
    elif status == "in_progress":
        status_colored = colored(f"◐ {status}", C.BOLD, C.YELLOW)
    else:
        status_colored = colored(f"○ {status}", C.GRAY)

    bar = progress_bar(completed, total)

    print(colored(f"[{now_str()}]", C.GRAY) + f"  확인 #{check_count}")
    print(f"  상태     : {status_colored}")
    print(f"  진행     : {colored(bar, C.BLUE)}")
    print(f"  완료/전체: {colored(str(completed), C.GREEN)} / {total}  "
          f"({colored(str(failed), C.RED)} 실패  "
          f"{colored(str(pending), C.GRAY)} 대기)")
    print(f"  경과시간 : {elapsed}")
    print()


def auto_collect(client, batch, job_info):
    """완료 시 batch_collect.py 의 결과 수집 로직을 직접 호출한다."""
    print(colored("✓ 배치 완료! 결과 수집을 시작합니다...", C.BOLD, C.GREEN))
    print()

    try:
        # batch_collect.py의 함수를 직접 import해서 사용
        sys.path.insert(0, str(BASE_DIR))
        from batch_collect import collect_results
        collect_results(client, batch)
    except ImportError:
        # batch_collect.py가 없으면 안내만 출력
        print(colored("  batch_collect.py를 찾을 수 없습니다.", C.YELLOW))
        print(f"  수동으로 실행하세요: python batch_collect.py")
    except Exception as e:
        print(colored(f"  결과 수집 오류: {e}", C.RED))
        print(f"  수동으로 실행하세요: python batch_collect.py")


def main():
    # ── 사전 확인 ──────────────────────────────────
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print(colored("오류: .env 파일에 OPENAI_API_KEY가 없습니다.", C.RED))
        sys.exit(1)

    if not JOB_FILE.exists():
        print(colored(f"오류: {JOB_FILE} 없음.", C.RED))
        print("먼저 python batch_submit.py 를 실행하세요.")
        sys.exit(1)

    with open(JOB_FILE, encoding="utf-8") as f:
        job_info = json.load(f)

    batch_id = job_info["batch_id"]

    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    print_header()
    print(f"  배치 ID  : {colored(batch_id, C.CYAN)}")
    print(f"  제출 시각: {job_info.get('submitted_at', '-')[:19]}")
    print(f"  총 요청  : {job_info.get('total_requests', '-')}건")
    print(f"  확인 주기: {CHECK_INTERVAL}초마다")
    print()
    print(colored("  Ctrl+C 로 모니터 종료 (배치 작업은 계속 진행됩니다)", C.GRAY))
    print()
    print("-" * 58)

    check_count = 0

    try:
        while True:
            check_count += 1

            try:
                batch = client.batches.retrieve(batch_id)
            except Exception as e:
                print(colored(f"[{now_str()}] API 호출 오류: {e}", C.RED))
                print(f"  {CHECK_INTERVAL}초 후 재시도합니다...")
                time.sleep(CHECK_INTERVAL)
                continue

            print_status(batch, job_info, check_count)

            # 종료 조건
            if batch.status == "completed":
                auto_collect(client, batch, job_info)
                print()
                print(colored("모니터를 종료합니다.", C.GRAY))
                break

            elif batch.status in ("failed", "expired", "cancelled"):
                print(colored(f"배치 작업이 {batch.status} 상태로 종료되었습니다.", C.RED))
                if batch.errors:
                    print(f"  오류 내용: {batch.errors}")
                break

            # 다음 확인까지 대기 (1초마다 카운트다운 표시)
            for remaining in range(CHECK_INTERVAL, 0, -1):
                print(
                    colored(f"  다음 확인까지 {remaining:2d}초...", C.GRAY),
                    end="\r",
                    flush=True,
                )
                time.sleep(1)
            print(" " * 30, end="\r")  # 카운트다운 줄 지우기

    except KeyboardInterrupt:
        print()
        print()
        print(colored("모니터를 종료했습니다. (배치 작업은 백그라운드에서 계속 진행됩니다)", C.GRAY))
        print(f"  상태 재확인: python batch_collect.py --check")
        print(f"  결과 수집  : python batch_collect.py")
        print()


if __name__ == "__main__":
    main()
