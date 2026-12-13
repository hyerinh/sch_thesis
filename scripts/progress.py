"""Text progress report for the experiment queue (run on the GPU server).

Reads queue.txt (config names in run order), queue_status.txt (written by
run_queue.sh) and results/<name>/progress.json (written by the runner).
Times are shown in KST.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rhs.harness import design_from_json  # noqa: E402

KST = 9 * 3600
LABEL = {"gpu_speedtest": "속도 측정", "gpu_hotpotqa": "HotpotQA 본실험",
         "gpu_multihoprag": "MultiHop-RAG 실험", "gpu_noise": "서빙 잡음 재실행",
         "gpu_prompt": "프롬프트 변형 점검"}
LABEL.update({k + "_large": v + " (7~9B)" for k, v in list(LABEL.items())})


def kst(ts):
    return time.strftime("%H:%M", time.gmtime(ts + KST))


def bar(frac, width=30):
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def dur(s):
    s = int(s)
    h, m = s // 3600, (s % 3600) // 60
    return f"{h}시간 {m}분" if h else f"{m}분"


def main():
    queue = [l.strip() for l in (ROOT / "queue.txt").read_text().splitlines() if l.strip()] \
        if (ROOT / "queue.txt").exists() else []
    status = {}
    if (ROOT / "queue_status.txt").exists():
        for line in (ROOT / "queue_status.txt").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                status[parts[0]] = parts[1]

    stages, sec_spent, units_done = [], 0.0, 0
    for name in queue:
        cfg = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
        n_h = len(design_from_json(cfg["design"]).harnesses())
        n_m = len(cfg["models"])
        n_q = cfg.get("n_questions") or 0
        p = {}
        pf = ROOT / "results" / name / "progress.json"
        if pf.exists():
            try:
                p = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                p = {}
        total = n_h * n_m
        done = p.get("done", 0)
        st = status.get(name, "대기")
        if p.get("status") == "finished":
            st = "finished"
        stages.append(dict(name=name, total=total, done=done, n_q=n_q, p=p, st=st, n_m=n_m))
        if p.get("sec_per_harness") and p.get("elapsed_s"):
            sec_spent += p["elapsed_s"]
            units_done += (p["elapsed_s"] / p["sec_per_harness"]) * n_q

    sec_per_unit = sec_spent / units_done if units_done else None
    remaining_units = sum((s["total"] - s["done"]) * s["n_q"] for s in stages
                          if s["st"] not in ("finished", "failed"))
    total_units = sum(s["total"] * s["n_q"] for s in stages)
    done_units = sum(s["done"] * s["n_q"] for s in stages)
    now = time.time()

    print("=" * 66)
    print(f"  RAG harness GPU 실험 진행 현황        갱신 {kst(now)} (한국 시각)")
    print("=" * 66)
    frac = done_units / total_units if total_units else 0
    line = f"  전체   {bar(frac)} {100 * frac:5.1f}%"
    if sec_per_unit and remaining_units:
        eta = remaining_units * sec_per_unit
        line += f"   남은 시간 약 {dur(eta)} (완료 예상 {kst(now + eta)})"
    print(line)
    print()
    for i, s in enumerate(stages, 1):
        f = s["done"] / s["total"] if s["total"] else 0
        st = {"running": "진행 중", "finished": "완료", "failed": "오류 발생",
              "대기": "대기"}.get(s["st"], s["st"])
        print(f"  {i}. {LABEL.get(s['name'], s['name']):<14} {bar(f, 24)} {100 * f:5.1f}%  "
              f"({s['done']}/{s['total']})  {st}")
        p = s["p"]
        if s["st"] == "running" and p:
            m = p.get("model", "")
            mi = p.get("model_index")
            extra = f"   현재 모델: {m}" + (f" ({mi}/{s['n_m']})" if mi else "")
            if p.get("last_s"):
                extra += f"   직전 설정 {p['last_s']}초"
            if p.get("eta_s"):
                extra += f"   이 단계 남은 시간 약 {dur(p['eta_s'])}"
            print(extra)
    print()
    if (ROOT / "queue_wait.txt").exists():
        print("  " + (ROOT / "queue_wait.txt").read_text(encoding="utf-8").strip())
    print("  (30초마다 자동 갱신. 이 창을 닫아도 서버 실험은 계속됩니다.)")


if __name__ == "__main__":
    main()
