"""3개 모델 추론속도 일관 측정 (동일 CPU, 동일 이미지셋).

GPU 로그(학습시 기록)와 별개로, 배포 가중치를 같은 조건에서 비교하기 위한 측정.
"""
import time
from pathlib import Path
from ultralytics import YOLO, RTDETR

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "dataset" / "road_mix_vzc" / "images" / "test"
IMGSZ = 512
N = 40          # 측정 이미지 수
WARMUP = 5
DEVICE = 0 if __import__("torch").cuda.is_available() else "cpu"  # GPU 있으면 자동 사용

imgs = sorted([str(p) for p in TEST_DIR.glob("*")])[: N + WARMUP]
print(f"images: {len(imgs)} | imgsz {IMGSZ} | device {DEVICE}\n")

# VAIFinalProject 내부 학습 결과 가중치
MODELS = [
    ("YOLO26n", "runs/detect/runs/02_yolo26n_road_mix_vzc/weights/best.pt", YOLO),
    ("YOLO26s", "runs/05_yolo26s_real_road_mix_vzc/weights/best.pt", YOLO),
    ("YOLO26l", "runs/03_yolo26l_road_mix_vzc/weights/best.pt", YOLO),
    ("RT-DETR-l", "runs/detect/runs/03_rtdetr_l_road_mix_vzc/weights/best.pt", RTDETR),
]

print(f"{'model':<12}{'infer ms/img':>14}{'FPS':>8}")
print("-" * 34)
for name, wpath, cls in MODELS:
    model = cls(str(ROOT / wpath))
    # warmup
    for p in imgs[:WARMUP]:
        model.predict(p, imgsz=IMGSZ, device=DEVICE, verbose=False)
    # measure
    speeds = []
    for p in imgs[WARMUP:]:
        r = model.predict(p, imgsz=IMGSZ, device=DEVICE, verbose=False)
        speeds.append(r[0].speed["inference"])  # ms, ultralytics 내부 측정
    ms = sum(speeds) / len(speeds)
    print(f"{name:<12}{ms:>14.1f}{1000 / ms:>8.1f}")
