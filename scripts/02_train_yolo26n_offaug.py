"""소수 클래스 오프라인 증강 데이터로 YOLO26n 재학습.

baseline(runs/detect/runs/02_yolo26n_road_mix_vzc)과 비교용.
- 동일: COCO pretrained(models/yolo26n.pt), epochs 50, imgsz 640, batch 16, 기본 aug ON
- 차이: data = data_aug.yaml (원본 train + 소수 클래스 증강 2,300장)
원본 run/가중치는 건드리지 않고 새 이름(06_yolo26n_offaug)으로 저장.
"""
from pathlib import Path
import os
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

DATA_YAML = PROJECT_ROOT / "dataset/road_mix_vzc/data_aug.yaml"
WEIGHT = PROJECT_ROOT / "models/yolo26n.pt"  # baseline과 동일한 COCO 사전학습 원본


def main():
    weight = str(WEIGHT) if WEIGHT.exists() else "yolo26n.pt"
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data_aug.yaml 없음 — 먼저 05_offline_aug_minority.py 실행: {DATA_YAML}")

    print("====================================")
    print("YOLO26n OFFLINE-AUG (minority) Training")
    print(f"Base model : {weight}")
    print(f"Data yaml  : {DATA_YAML}")
    print("====================================")

    model = YOLO(weight)
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="06_yolo26n_offaug",
        exist_ok=False,
        pretrained=True,
        patience=15,
        save=True,
        plots=True,
        val=True,
    )

    print("\nBest weight:")
    print(PROJECT_ROOT / "runs/detect/06_yolo26n_offaug/weights/best.pt")


if __name__ == "__main__":
    main()
