# CLAUDE.md

이 파일은 Claude Code가 **VAIFinalProject** 작업 시 참고하는 프로젝트 가이드다.
FVE3011 자동차인공지능(Automotive AI) 기말 프로젝트 — **DrivingAssis** 운전 코칭 서비스의
객체탐지 학습·평가·발표 자료를 다루는 개인 레포지토리.

## ⚠️ 핵심 규칙

- **이 레포(VAIFinalProject)가 개인 작업 공간**이다. 모든 산출물(스크립트·그림·PPT)은 여기에 둔다.
- **`VLMDrivingAssis`는 공용 레포**다. 절대 수정·오염하지 말 것. 학습된 `.pt` 가중치를 그쪽으로
  복사해 넣는 것 외엔 손대지 않는다.
- **COCO는 학습 데이터가 아니다.** Transfer Learning의 *사전학습 가중치*(pretrained)일 뿐.
  실제 학습 데이터셋 = **BDD100K + VZC**. 발표에서 COCO를 "학습 데이터셋"으로 표현하지 말 것.
- **Augmentation 비교**는 *Ultralytics 기본 aug ON* vs *noAug* 로 한다.
  무거운 `_aug` 변형(`*_aug`)이 아니라 **기본 모델 vs noAug**가 정답.
- VZC를 추가한 이유 서사: **신호등처럼 매우 작은 객체를 보완**하기 위함.
- 데이터 수치는 아래 **Dataset Build Summary(권위 수치)**를 단일 출처로 사용한다.

## 환경 주의사항 (WSL)

- WSL의 `/mnt/c/...` 경로를 **Windows `python.exe`로 실행하면 파일을 못 읽는다.**
  스크립트/데이터 경로는 `C:/Users/...` 형식(드라이브 문자)으로 지정해야 한다.
  (예: `data.yaml`의 `path: C:/Users/jiwlee/PycharmProjects/VAIFinalProject/...`)
- GPU 학습은 Windows 쪽에서 수행됨. 현재 WSL 셸은 CPU-only 일 수 있어
  `bench_speed.py`는 GPU 환경에서 돌려야 의미 있는 속도가 나온다.
- 한글 콘솔(cp949)에서 em-dash 등 출력 시 `UnicodeEncodeError`는 콘솔 인코딩 문제일 뿐
  파일 자체는 정상이다. 파일 손상으로 오해하지 말 것.

## 데이터셋

- **클래스 9종** (data.yaml 순서): `bike, bus, car, motor, person, rider, traffic light, traffic sign, truck`
- 위치: `dataset/road_mix_vzc/` (YOLO 포맷, `images/{train,val,test}` + `labels/...`)
- `dataset/road_mix_coco/`는 참고용 변형. **실제 사용 = `road_mix_vzc`**.

### Dataset Build Summary (권위 수치 — 단일 출처)

- 구성: **BDD100K** 10,000 imgs / 185,930 anno + **VZC** 2,954 imgs / 25,497 anno
  = **총 12,954 imgs / 211,427 objects**
- Split: **Train 8,842 / Val 2,512 / Test 1,600** (Train = BDD 70% + VZC 80% 등)
- 클래스 분포(전체 합계, 불균형 ~224배):
  car 102,837 · traffic light 52,381 · traffic sign 34,724 · person 13,425 ·
  truck 4,243 · bus 1,660 · bike 1,039 · rider 658 · motor 460

## 모델 & 결과 (Test set, img 512)

| 모델       | mAP@50 | mAP@50-95 | 학습시간 | 추론(ms/img) |
|-----------|--------|-----------|---------|-------------|
| YOLO26n   | 0.381  | 0.208     | 3.4h    | 2.1         |
| YOLO26s   | 0.545  | 0.315     | 8.0h    | 측정 필요(GPU) |
| RT-DETR-l | 0.566  | 0.324     | 11.6h   | 10.6        |

- Augmentation 효과 (mAP@50, aug ON vs noAug):
  YOLO26n 0.381 vs 0.269 · RT-DETR-l 0.566 vs 0.493
- 가중치 경로(레포 내부 학습 결과):
  - YOLO26n: `runs/detect/runs/02_yolo26n_road_mix_vzc/weights/best.pt`
  - YOLO26s: `runs/05_yolo26s_real_road_mix_vzc/weights/best.pt`
  - YOLO26l: `runs/03_yolo26l_road_mix_vzc/weights/best.pt`
  - RT-DETR-l: `runs/detect/runs/03_rtdetr_l_road_mix_vzc/weights/best.pt`

## 디렉터리 구조

```
VAIFinalProject/
├── CLAUDE.md                    # 이 파일
├── PPT_DRAFT.md                 # 발표 슬라이드 스크립트 (서비스 중심 22슬라이드)
├── DrivingAssis_발표초안.pptx    # 생성된 발표 파일 (build_pptx.py 산출물)
├── dataset/
│   ├── road_mix_vzc/            # ★ 실제 학습 데이터 (BDD100K + VZC)
│   └── road_mix_coco/           # 참고용 변형
├── runs/                        # 학습 결과 (best.pt 등)
├── figures/ppt/                 # PPT용 그림 fig1~fig3
└── scripts/
    ├── 01_build_road_mix_vzc.py # 데이터셋 빌드
    ├── 02_train_*.py            # 모델별 학습 (yolo26n/s/l, rtdetr, *_noAug)
    ├── 03_eval*.py              # 평가
    ├── make_ppt_figures.py      # PPT 그림 3종 생성
    ├── bench_speed.py           # 3모델 추론속도 일관 측정 (GPU 필요)
    └── build_pptx.py            # .pptx 생성
```

## 발표 컨셉 (최종 발표 — 서비스 중심)

이건 객체탐지 벤치마크 발표가 아니라 **DrivingAssis 서비스 기술** 발표다.
구조: 서비스 → 타겟시장(양면시장: User B2C / Customer B2B) → 아키텍처/SW →
학습데이터(30pts) → 모델(30pts, *실서비스용 3-티어 배포 전략* 포함) → 분석(20pts).

- 탐지 백본 + **DriveVLM 3-stage Chain-of-Thought VLM 코칭**(Qwen2.5-VL) 조합.
- "실서비스엔 어떤 모델?" → 3-티어 배포(엣지=YOLO26n / 표준=YOLO26s / 고정밀=RT-DETR-l) 논거 제시.

### 교수님 평가 루브릭 (총 100pts)

- **학습데이터 30**: 2개 이상 데이터셋 · 전처리 · 클래스 분포 시각화
- **CNN 모델 30**: 모델 선정 근거 · 학습 설정 · 2개 이상 비교 · train/test split · Data Aug 전후
- **SW개발 20**: UI 설계 · 실시간 속도개선 · DEMO
- **분석 20**: 데이터/결과/속도 분석 · 결론

## 자주 쓰는 명령

```bash
# PPT 그림 재생성
python scripts/make_ppt_figures.py        # → figures/ppt/*.png

# PPT 파일 재빌드
python scripts/build_pptx.py              # → DrivingAssis_발표초안.pptx

# 추론속도 측정 (GPU 환경에서)
python scripts/bench_speed.py
```

## 남은 작업

- GPU에서 `bench_speed.py` 실행 → YOLO26s 추론속도 채우기.
- PowerPoint에서 레이아웃 미세조정, DEMO GIF/캡처 삽입.
