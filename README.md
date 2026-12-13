# rag-harness-study

**무엇이 RAG 비교의 승자를 정하는가: 평가 harness 공개 수준에 따른 비교 신뢰성 분석**에 쓴 실험 코드와 분석 결과입니다.

RAG 에이전트 평가에서 harness 설정만 바꿨을 때 모델 간 비교가 얼마나 흔들리는지 측정합니다. 바꾸는 설정은 검색기, 청크 크기, top-k, 재순위화, 프롬프트, 에이전트 루프, 정답 파서, 채점 지표입니다. 이를 바탕으로 어떤 항목을 공개해야 비교 결론을 믿을 수 있는지 정량화합니다.

## 주요 결과

- 검색 쪽 요인(검색기, 청크, top-k, 재순위화)과 에이전트 루프는 점수와 보고 가능한 격차를 크게 바꿉니다(공개하지 않으면 최대 44%p). 하지만 모든 모델을 같은 방향으로 움직여 순위는 거의 바꾸지 않습니다.
- 프롬프트, 정답 파서, 채점 지표를 포함하면 harness 분산이 모델 분산의 2.8~20배가 됩니다. 이 세 요인이 잡음을 고려한 공개 가치(Shapley)의 87~99%를 차지합니다.
- 프롬프트 효과의 상당 부분은 짧은 생성 길이 상한 아래에서 추론을 요구한 데서 생깁니다.
- 7~9B 모델에서도 harness 간 점수 범위는 줄지 않습니다.
- 추론 엔진(llama.cpp ↔ vLLM)을 바꾸면 출력은 대부분 달라지지만, 비교 결론은 거의 유지됩니다.

## 실험 규모

| 항목 | 내용 |
|---|---|
| 모델 | 소형 6종: Qwen2.5-1.5B/3B, Gemma-2-2B, Granite-3.3-2B, Llama-3.2-3B, Phi-4-mini<br>대형 4종: Qwen2.5-7B, Gemma-2-9B, Granite-3.3-8B, Llama-3.1-8B |
| 데이터 | HotpotQA 200문항, MultiHop-RAG 200문항(시드 0) |
| 설계 | 실행 요인 6개 × 2수준 완전요인설계(64 harness), 사후 요인(파서 2 × 지표 3) 포함 시 384 harness |
| 생성 | vLLM 0.35, bf16, temperature 0(본 실험) / llama.cpp b11269, Q8_0 GGUF(예비 실험) |
| 결과 | 문항 단위 278,400건(GPU) |

## 구조

```
rhs/                 핵심 라이브러리
  harness.py         harness 요인 공간, 공개 수준(L0~L4, E1~E3), 실험 설계
  data.py            HotpotQA·MultiHop-RAG 준비, 청킹
  retrieval.py       BM25·dense(bge-small)·cross-encoder 재순위화, 디스크 캐시
  generators.py      vLLM / llama.cpp / OpenAI 호환 / HF / mock 백엔드, 생성 캐시
  pipeline.py        single · decompose 루프, 프롬프트(minimal, minimal_alt, reasoning, reasoning_long)
  metrics.py         strict/tagged 파서 × EM/F1/acc(단어 경계 포함 일치)
  analysis.py        분산 분해, 순위 역전, VDR/MCR/GAP, 편향 보정, 잡음 인지형 지표, Shapley 값
  runner.py          모델 × harness × 문항 실행, 이어하기 지원
scripts/             실행·분석·그림 스크립트
configs/             실험 설정(gpu_*: 본 실험, pilot/noise/supp: 노트북 예비 실험)
results/             실행별 설정과 분석 결과(analysis/*.csv, *.json, *.md)
tests/               분석 지표 합성 검증, mock end-to-end 테스트
```

## 실행

Python 3.11 이상과 CUDA GPU가 필요합니다. 본 실험은 vLLM을 사용합니다(Linux).

```bash
python -m venv .venv
.venv/bin/pip install vllm==0.35.0 -r requirements.txt
```

데이터 준비(후보 500문항, 실험 시 시드 0으로 200문항 추출):

```bash
.venv/bin/python scripts/prepare_data.py hotpotqa --n 500
.venv/bin/python scripts/prepare_data.py multihoprag --n 500
```

실험 실행(모델마다 vLLM 서버를 자동으로 띄우고 내립니다. 중단해도 같은 명령으로 이어서 실행됩니다):

```bash
bash scripts/run_queue.sh gpu_hotpotqa gpu_prompt gpu_noise gpu_multihoprag
bash scripts/run_queue.sh gpu_hotpotqa_large gpu_prompt_large gpu_noise_large gpu_multihoprag_large
```

분석:

```bash
python scripts/analyze.py results/gpu_hotpotqa                       # 분산 분해, 역전, 공개 수준, Shapley
python scripts/prompt_controls.py results/gpu_hotpotqa results/gpu_prompt
python scripts/engine_compare.py results/pilot_hotpotqa results/gpu_hotpotqa   # 엔진 교체 비교
python scripts/model_sets.py results/model_sets_hotpotqa results/gpu_hotpotqa results/gpu_hotpotqa_large
bash scripts/run_final_v2.sh                                          # 전체 분석·표·그림 일괄 생성
```

테스트:

```bash
python -m pytest -q tests
```

## 참고

- 문항 단위 원자료(`records.jsonl`, 실행당 최대 85MB)는 용량 때문에 저장소에 포함하지 않았습니다. `results/*/analysis/`에 논문의 모든 표·그림을 만든 집계 결과가 있습니다.
- 예비 실험(`configs/pilot_hotpotqa.json` 등)은 `tools/llama.cpp/llama-server`와 `models/*.gguf`가 필요하며, 둘 다 저장소에서 제외했습니다.
- Gemma와 Llama는 접근 승인이 필요 없는 unsloth 미러 저장소를 사용했습니다.
