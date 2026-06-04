# DrivingAssis — 최종 발표 PPT 초안

> FVE3011 자동차인공지능 Term Project · Team DrivingAssis
> 이지원(Detection) · 박준형(UI/UX) · 김두훈(VLM)
>
> **발표 컨셉**: "우리는 객체검출 과제를 한 게 아니라, **운전 코칭 AI 서비스**를 만들었다."
> 흐름: 서비스 → 시장 → 시스템/SW → **데이터 수집·전처리 → 모델 설계·선택 → 학습 → 평가** → 결론.
> 기술(YOLO·VLM)은 서비스를 떠받치는 근거로 배치.
>
> 평가 배점 매핑: 학습데이터 30(Part D) · CNN모델 30(Part E~G) · SW개발 20(Part B/C) · 분석 20(Part H)
> ※ 모든 수치는 `VAIFinalProject` 실제 학습/평가 로그 기반 (2026-06-03 재검증).
> ※ 과거 학습 스크립트 fallback 버그로 "YOLO26s"에 실제 YOLO26l이 저장돼 있었음 → 진짜 26s 재학습 완료, 본 문서는 정정된 라벨(n/s/l/RT-DETR 4종).
> 발표용 그래프: `figures/ppt/` (재생성 `python scripts/make_ppt_figures.py`)

---

# 🎬 PART A. 서비스 (Hook & Vision)

## Slide 1 — 표지
- **DrivingAssis** — 블랙박스 영상을 운전 코칭 리포트로 바꾸는 AI 서비스
- 부제: "내 운전, 무엇이 위험했을까?" — 검출(YOLO) + 코칭(VLM) 하이브리드
- 팀원 / 과목 / 날짜 · (배경: RESULTS 화면 캡처)

## Slide 2 — 문제 정의 (왜 이 서비스인가)
- 한국 블랙박스 보급률 **88.9%(세계 1위)** → 매일 수억 분의 주행 영상이 쌓이지만 **그냥 버려진다**
- 초보운전자: "사고 날 뻔했는데 뭐가 문제였는지" 알려주는 곳이 없음
- 기존 ADAS는 *실시간 경고*만 — **사후 복기·코칭·기록**은 공백
- → "녹화된 영상을 자동으로 분석해 **코칭 리포트**로 돌려주는 서비스"가 없다

## Slide 3 — 서비스 한 줄 정의 & 데모 미리보기
- **"블랙박스 영상 한 편 → 한 페이지 운전 리포트, 60초 안에"**
- 입력: 블랙박스 영상 / 출력: 안전점수 · 위험 타임라인 · 키 모먼트 3컷 · 한국어 코칭
- (30초 데모 GIF 1컷 — 분석→리포트 전환)

---

# 👥 PART B. 타겟 시장 (양면 시장 모델)

## Slide 4 — 우리는 양면 시장(Two-Sided Market)을 노린다
```
   [ User · B2C ]            데이터·참여               [ Customer · B2B ]
   운전 영상을 올리고     ──────────────────▶      집계·분석을 구매하는
   코칭을 받는 사람                                  돈을 내는 고객
        ▲                                                  │
        └───────────── 무료/프리미엄 코칭 ◀───────────────┘
```
- **User**가 모이면 주행 데이터가 쌓이고 → **Customer**(보험·학원·렌터카)가 그 분석을 산다
- 데이터가 서비스를 키우는 **플라이휠** 구조

## Slide 5 — User (B2C, 서비스 사용자)
| 세그먼트 | 누구 | 니즈 |
|---|---|---|
| ⭐ **초보운전자** (핵심) | 면허 1~3년·장롱면허·첫 차 구매자 | 운전 실력 향상·사고 예방·**보험료 절감** |
| 운전 콘텐츠 제작자 | 운전연수 유튜버·블랙박스 리뷰 | 영상 자동 분석·위험구간 자동 태깅 |
| 커뮤니티 사용자 | 네이버카페·보배드림 | 객관적 분석·토론 자료 |
| 법인 차량 운전자 | 배달·영업·회사 차량 | 안전 교육·운전 습관 개선 |

→ **진입점은 초보운전자** (가장 절실하고 보험료 인센티브로 동기 명확)

## Slide 6 — Customer (B2B, 돈을 내는 고객)
| 고객 | 예시 | 가치 |
|---|---|---|
| 🏦 **보험사** | 삼성화재·DB손보·현대해상 | 사고율 감소·**UBI 고도화** |
| 🚗 **운전학원** | 면허학원·방문연수 | **수강생 피드백 자동화** |
| 🚙 **렌터카** | 롯데·SK렌터카 | 사고위험 고객 선별 |
| 💬 자동차 커뮤니티 | 네이버카페·보배드림 | AI 분석 기능·체류시간 증가 |

→ 1순위 B2B는 **보험사(UBI 데이터)** — 명확한 ROI(사고율↓ = 손해율↓)

## Slide 7 — 비즈니스 모델
- **B2C**: Freemium (기본 리포트 무료 → 상세 코칭·이력 구독)
- **B2B**: API/라이선스 + **UBI 데이터 파트너십**(보험사), SaaS(학원·렌터카)
- 차별점: 단순 "검출"이 아니라 **VLM 기반 한국어 코칭** → 사람이 읽는 피드백

---

# 🛠 PART C. 시스템 아키텍처 & SW (SW개발 20pts)

## Slide 8 — 전체 시스템 (서비스 파이프라인)
```
블랙박스 영상 ─▶ ① YOLO 검출 ─▶ ② 이벤트 추출 ─▶ ③ VLM 코칭 ─▶ ④ 리포트
              core/detector   event_extractor    core/vlm      scorer+overlay
              (객체)          (위험 순간만)       (한국어 코칭)  (점수·주석영상)
```
- **설계 철학**: 검출은 "재료", **VLM 코칭이 최종 제품**
- VLM을 모든 프레임이 아닌 **위험 이벤트(영상당 5~10회)에만** 호출 → 비용·속도·품질 동시 확보
- 모듈 교체형: `USE_REAL_YOLO`, `USE_REAL_VLM`, `YOLO_MODEL` 환경변수로 모델/티어 스왑

## Slide 9 — VLM 코칭 (차별화 엔진) ★
- **Qwen2.5-VL-7B** (4-bit NF4 양자화, ~5GB VRAM) — DriveVLM(Tsinghua 2024) **3-stage CoT**:
  1. Scene Description — 도로 상황 묘사
  2. Scene Analysis — 초보운전자 관점 위험 분석
  3. Action Planning — 즉시 취할 행동 3단계
- `event.type`(급근접·보행자·신호변화)을 컨텍스트로 주입 → 해당 위험에 집중
- 실제 출력 예 (앞차 급접근):
  > "전방 차량과의 거리가 매우 짧아져 사고 위험이 높습니다. 즉시 감속하고 안전거리를 확보하십시오…"

## Slide 10 — UI / UX (SW 개발)
- Gradio **4-state 화면 머신**: IDLE → UPLOADED → ANALYZING → RESULTS
- 다크 시네마틱 디자인 시스템(signal-green 단일 강조, CSS 2,600줄)
- RESULTS: 안전점수 한 줄 평가 · severity 타임라인 · 키 모먼트 3카드 · 주석 영상
- 한글 코칭 PIL 오버레이 · 브라우저 호환 H.264 트랜스코드

## Slide 11 — DEMO (실연) ★
- 업로드 → ANALYZING(라이브 bbox) → RESULTS(점수·타임라인·코칭) 풀 시연
- 실행: `run_full.bat` (real YOLO + real VLM) · (백업 녹화 준비)

---

# 🟦 PART D. 데이터 수집 및 전처리 (학습데이터 30pts)

## Slide 12 — 데이터 수집 (2종 이상 + 조합 근거)
| 출처 | 이미지 | annotation | 역할 |
|---|---|---|---|
| **BDD100K** (HF `dgural/bdd100k`) | 10,000 | 185,930 | 도로 주행 메인 (차량·보행자·표지판) |
| **VZC Traffic-Light** | 2,954 | 25,497 | **신호등 등 소형 객체 보완** |
| **최종 `road_mix_vzc`** | **12,954** | **211,427** | 학습 데이터셋 |

- **스토리**: BDD 단독 → 신호등처럼 작은 객체가 약함 → **VZC 추가로 보완**
- ⚠️ COCO는 학습 데이터 ❌ = **Transfer Learning 사전학습 가중치** (Part E)
- 9 클래스: `bike·bus·car·motor·person·rider·traffic light·traffic sign·truck`

## Slide 13 — 전처리 파이프라인 (`01_build_road_mix_vzc.py`)
1. **라벨 포맷 통일** → YOLO 정규화 `xywh` (BDD: FiftyOne 정규화 bbox / VZC: COCO 절대좌표 → 변환)
2. **클래스 9종 리매핑** (bicycle→bike, pedestrian→person, motorcycle→motor …; `train` 제외)
3. **bbox 검증/클리핑** — `0≤xc,yc≤1`, `0<w,h≤1` 벗어나면 폐기 (좌표 오류 차단)
4. **VZC 카테고리 → traffic light 단일 통합** (소형 객체 보강)

## Slide 14 — 데이터 분리 (누수 방지)
| Split | 구성 | 이미지 수 |
|---|---|---|
| Train | BDD 70% + VZC train_v1 80% | **8,842** |
| Val | BDD 20% + VZC train_v1 20% | **2,512** |
| Test | BDD 10% + VZC **test_v1 100%** | **1,600** |

- **이미지 단위** 랜덤 분리(seed=42) → 한 이미지가 두 split에 안 들어감
- **VZC test_v1(별도 파일)을 test로 고정** → train↔test 소스 분리, 누수 차단

## Slide 15 — 데이터 분석 (클래스 불균형) 📊 `figures/ppt/fig1_class_distribution.png`
- car 102,837 / traffic light 52,381 / traffic sign 34,724 … **motor 460(최소)**
- **car ≈ motor의 약 224배** → 심한 불균형 → 소수 클래스 recall 저하 예측 (Part G에서 확인)
- VZC 추가로 **traffic light 52,381개** 확보 → 소형 객체 학습 신호 대폭 보강

---

# 🟩 PART E. 모델 설계 및 선택 (CNN모델 30pts)

## Slide 16 — 후보 모델 (경량 vs 정밀 · CNN vs Transformer)
| 모델 | 계열 | 파라미터 | 선정 의도 |
|---|---|---|---|
| YOLO26n | CNN nano | ~2.4M | 온디바이스·실시간 후보 |
| **YOLO26s** | CNN small | **9.95M** (검증됨) | 정확도-속도 균형 후보 |
| YOLO26l | CNN large | ~28M | YOLO 계열 정확도 상한 |
| RT-DETR-l | Transformer | ~32M | 정확도 상한선 비교군 |

## Slide 17 — Transfer Learning
- 네 모델 모두 **COCO 사전학습 → BDD+VZC fine-tune** (`pretrained=True`)
- COCO는 "학습 데이터"가 아니라 **사전학습 지식**으로 활용 → 제한된 도메인 데이터에서 빠른 수렴
- **설계 의도**: 단일 모델이 아니라 *비교*를 통해 서비스 티어(경량/균형/정밀)를 정한다

---

# 🟨 PART F. 모델 학습 (CNN모델 30pts)

## Slide 18 — 학습 설정
- Epochs **50**(patience 15) · imgsz **640**(train) · optimizer **auto**(AdamW, lr≈7.7e-4)
- batch 16(n,s)/4(l,detr) · GPU **RTX 2060 SUPER(8GB)**
- 학습/테스트 분리, **Test 1,600장 학습 미사용** → 일반화 평가
- 학습시간: YOLO26n 3.4h · YOLO26s 4.0h · YOLO26l 8.0h · RT-DETR-l 11.6h

## Slide 19 — Augmentation 유무 비교 (과제 요건)
> Ultralytics 기본 학습 = **학습 중 on-the-fly augmentation ON** (데이터를 미리 늘린 게 아님).
> 비교는 **기본(aug ON) vs noAug** — 통제변인(epochs·imgsz·batch·model) 전부 동일, aug 파라미터만 차이.

| 그룹 | hsv / mosaic / fliplr / randaugment / erasing |
|---|---|
| 기본(ON) | 0.015·0.7·0.4 / 1.0 / 0.5 / ON / 0.4 (Ultralytics 디폴트) |
| noAug | 전부 0 / null |

- ⚠️ 별도 커스텀 aug 실험(epochs 100·imgsz 512)은 **통제변인 불일치 + 성능 저하**로 비교에서 제외 (효과는 Part G)

---

# 🟧 PART G. 모델 평가 (CNN모델 30pts)

## Slide 20 — 평가 설정 & 모델 비교 📊 `figures/ppt/fig2_model_comparison.png`
- Test 1,600장 · imgsz **512** · conf 0.25 · IoU 0.70 · 전 모델 동일 조건(공정 비교)

| 모델 | P | R | **mAP50** | mAP50-95 |
|---|---|---|---|---|
| YOLO26n | 0.575 | 0.356 | 0.381 | 0.208 |
| YOLO26s | 0.618 | 0.441 | 0.473 | 0.265 |
| YOLO26l | 0.700 | 0.495 | 0.545 | 0.315 |
| **RT-DETR-l** | 0.683 | 0.517 | **0.566** | **0.324** |

- **mAP50 단조 증가: n(0.381) < s(0.473) < l(0.545) < RT-DETR(0.566)** → 모델 크기 스케일링이 데이터에 잘 반영
- RT-DETR 최고, **YOLO26l이 RT-DETR의 96%를 YOLO 속도로** 달성

## Slide 21 — Augmentation 효과 📊 `figures/ppt/fig3_augmentation_effect.png`
| 모델 | aug ON | noAug | Δ mAP50 |
|---|---|---|---|
| YOLO26n | 0.381 | 0.269 | **+0.112** |
| YOLO26s | 0.473 | 0.338 | **+0.135** |
| RT-DETR-l | 0.566 | 0.493 | **+0.073** |
- 증강은 세 모델 모두 유효 — 특히 **CNN(YOLO) 계열 효과 큼(+0.11~0.14)**, **Transformer(RT-DETR)는 상대적으로 작음(+0.07)**
- 해석: YOLO은 inductive bias가 강해 데이터 다양성(aug)에 더 민감, RT-DETR은 self-attention으로 이미 전역 문맥을 봐 aug 의존도가 낮음
- noAug는 조기종료 빈발(26s: epoch 27/50) → 증강 없이는 일반화가 빨리 정체

## Slide 22 — 에러 분석 (confusion matrix) 📊 `figures/yolo26s/`, `figures/yolo26l/`
- **Precision > Recall** 전 모델 공통 → 주 에러는 **미검출(FN)**, 오탐(FP) 아님
- 소수 클래스(motor·rider·bike) recall 저하 → **Slide 15 데이터 불균형과 직접 연결**

## Slide 23 — 처리속도 & 티어 의사결정 ★
| 모델 | 추론(GPU) | 추정 FPS | 학습 |
|---|---|---|---|
| YOLO26n | 2.1ms | ~476 | 3.4h |
| YOLO26s | 2.2ms | ~455 | 4.0h |
| YOLO26l | ~16.8ms | ~60 | 8.0h |
| RT-DETR-l | 10.6ms | ~94 | 11.6h |

**결론: 단일 모델이 아니라 3-티어 배포 전략**
| 티어 | 모델 | 근거 | 적용처 |
|---|---|---|---|
| 온디바이스 | YOLO26n | 2.1ms 초경량 | 블랙박스 펌웨어·모바일 |
| **기본 서비스** | **YOLO26s** | 0.473을 9.95M·2.2ms로 → 정확도-비용 균형 | B2C 웹 분석 |
| 정밀/프리미엄 | YOLO26l · RT-DETR-l | 0.545 / 0.566 최고 정확도 | 보험사 사고분석 |
- 전 모델 실시간(30 FPS) 충족 → 티어 선택은 정확도/비용 트레이드오프
- ※ 속도는 imgsz 512 참고치, 정밀 재측정 `bench_speed.py` · 데모 앱은 4개 가중치 모두 탑재

---

# 🟪 PART H. 분석 & 마무리 (분석 20pts)

## Slide 24 — 종합 분석
- 객체검출은 *수단*, **VLM 코칭 서비스가 결과물** — "진짜 쓸 것 같은 앱"
- 모델: 크기↑ → 정확도↑(단조)지만 **천장 ~0.57** (불균형·소형 객체 한계)
- 실 서비스 기본값 = **YOLO26s** (정밀 26l/RT-DETR, 온디바이스 26n 티어 병행)
- Transfer Learning + BDD·VZC 결합 + augmentation으로 제한된 데이터에서 성능 확보

## Slide 25 — 개선사항
- 클래스 불균형 완화 (소수 클래스 오버샘플링·copy-paste)
- imgsz 640 재평가 → 소형 객체(신호등·motor) recall 회복
- VLM 코칭 고도화 · TTS 음성 코칭 · 모바일 온디바이스 실증
- 보험사 UBI 파일럿 → 데이터 플라이휠 가동

## Slide 26 — 마무리 / Q&A
- 한 줄 요약: "버려지던 블랙박스 영상을, 운전을 바꾸는 코칭으로"
- 데모 링크/QR · 팀 역할 분담 (이지원 Detection · 박준형 UI/UX · 김두훈 VLM)

---

## 참고 문헌
- **DriveVLM** (Tsinghua, 2024) — CoT 3-stage prompting
- **DriveVLM-Dual** (2024) — VLM + classical pipeline hybrid
- **DEVA** (2024) — mobile real-time blackbox analysis

> UI 디자인 영감: Tesla / Nauto / Motive 의 dark cinematic UX 패턴.
