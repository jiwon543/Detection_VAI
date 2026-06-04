# Detection_VAI

> **BDD100K + VZC** 혼합 데이터셋으로 **YOLO26(n·s·l)** 와 **RT-DETR-l** 을 비교 학습한 객체 검출 프로젝트
> FVE3011 자동차인공지능 Term Project — Detection part

운전 코칭 서비스 **DrivingAssis** 의 검출 엔진. 도로 주행 영상에서 9개 클래스(차량·보행자·신호등 등)를 검출하고, 경량(엣지)부터 고정밀(서버)까지 **모델 티어**를 비교한다.

---

## 📊 핵심 결과 (Test set 1,600장 · img 512)

| 모델 | 계열 | 파라미터 | **mAP@50** | mAP@50-95 | 추론(GPU) | 학습 |
|---|---|---|---|---|---|---|
| YOLO26n | CNN nano | 2.4M | 0.381 | 0.208 | 2.1 ms | 3.4 h |
| **YOLO26s** | CNN small | 9.95M | **0.473** | 0.265 | 2.2 ms | 4.0 h |
| YOLO26l | CNN large | ~28M | 0.545 | 0.315 | ~16.8 ms | 8.0 h |
| **RT-DETR-l** | Transformer | ~32M | **0.566** | **0.324** | 10.6 ms | 11.6 h |

![모델 비교](figures/ppt/fig2_model_comparison.png)

- **mAP50이 모델 크기에 따라 단조 증가** (n < s < l < RT-DETR)
- **YOLO26s = 효율 스위트스팟**: 9.95M·2.2ms로 0.473 달성 → 대량 영상 처리에 최적 (서비스 기본값)
- **YOLO26l은 RT-DETR에 열세(dominated)**: RT-DETR이 더 빠르고(10.6 < 16.8ms) 더 정확(0.566 > 0.545)

![속도-정확도 트레이드오프](figures/ppt/fig5_speed_accuracy.png)

---

## 🗂 데이터셋

| 출처 | 이미지 | annotation | 역할 |
|---|---|---|---|
| [BDD100K](https://huggingface.co/datasets/dgural/bdd100k) | 10,000 | 185,930 | 도로 주행 메인 |
| [VZC Traffic-Light](https://huggingface.co/datasets/vzc-research-chapter/vzc-traffic-light-dataset) | 2,954 | 25,497 | 신호등 등 소형 객체 보완 |
| **road_mix_vzc** | **12,954** | **211,427** | 최종 (9 클래스) |

- 9 클래스: `bike · bus · car · motor · person · rider · traffic light · traffic sign · truck`
- Split: Train 8,842 / Val 2,512 / Test 1,600 (이미지 단위 분리, VZC test_v1 분리 → **누수 없음**)
- COCO는 학습셋이 아니라 **Transfer Learning 사전학습 가중치**로만 사용

---

## 🔬 실험

### Augmentation ablation (Ultralytics 기본 aug ON vs OFF)
![증강 효과](figures/ppt/fig3_augmentation_effect.png)

증강은 세 모델 모두 유효 — **CNN(YOLO) 계열 효과 큼(+0.11~0.14)**, **Transformer(RT-DETR)는 상대적으로 작음(+0.07)**.

### 클래스 불균형 ↔ Recall
![불균형-recall](figures/ppt/fig6_imbalance_recall.png)

train 인스턴스가 적은 소수 클래스(motor·rider·bike)일수록 recall이 낮음 (Spearman ρ ≈ 0.87). 미검출(FN)이 주 에러.

---

## 🚀 실행

```bash
# 0) 환경 (Python 3.13)
pip install ultralytics fiftyone albumentations

# 1) 데이터셋 빌드 (BDD+VZC → YOLO 포맷)
python scripts/01_build_road_mix_vzc.py

# 2) 학습 (모델별)
python scripts/02_train_yolo26s.py      # 26n / 26l / rtdetr 도 동일 패턴

# 3) 평가 (03_eval.py 의 MODEL_TYPE 만 바꿔 실행)
python scripts/03_eval.py               # test@512, per-class metric + confusion matrix

# 4) 발표용 그래프 생성
python scripts/make_ppt_figures.py
```

> COCO 사전학습 가중치는 `YOLO("yolo26s.pt")` 처럼 파일명만 주면 Ultralytics가 자동 다운로드.

---

## 📁 구조

| 폴더 | 내용 |
|---|---|
| `scripts/` | 데이터빌드(01) · 학습(02) · 평가(03) · 그래프(make_*) |
| `figures/` | 평가 그림 + 발표용 그래프(`ppt/`) |
| `PPT_DRAFT.md` | 발표 슬라이드 초안 (최신 수치) |
| `STRUCTURE.md` | **상세 폴더 가이드** (모델↔run↔figure 매핑) |

> `dataset/` · `runs/` · `models/`(가중치)는 용량 때문에 미포함 — 스크립트로 재생성/자동 다운로드.

---

*Detection: 이지원 · 객체검출 + VLM 코칭 하이브리드 서비스 DrivingAssis 의 일부.*
