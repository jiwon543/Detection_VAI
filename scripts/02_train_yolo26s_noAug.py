"""YOLO26s No-Augmentation 학습 (최종 선정 모델 aug ablation용).

최종 서비스 모델(YOLO26s)에 한해 augmentation 효과를 보이기 위한 noAug 짝.
- aug ON 짝: runs/05_yolo26s_real_road_mix_vzc (mAP50 0.473)
- 본 스크립트: 동일 조건 + augmentation 전부 OFF → runs/detect/06_train_yolo26s_noAug
"""
from pathlib import Path
import os
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

DATA_YAML = PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml"
# COCO 사전학습 (aug ON 학습과 동일 원본) — models/ 우선, 없으면 루트, 그것도 없으면 자동 다운로드
WEIGHT = next((p for p in [PROJECT_ROOT / "models/yolo26s.pt", PROJECT_ROOT / "yolo26s.pt"]
               if p.exists()), PROJECT_ROOT / "models/yolo26s.pt")

NO_AUG_ARGS = dict(
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.0,
    mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
    bgr=0.0, erasing=0.0, auto_augment=None, close_mosaic=0,
)


def main():
    weight = str(WEIGHT) if WEIGHT.exists() else "yolo26s.pt"
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml 없음: {DATA_YAML}")

    print("====================================")
    print("YOLO26s No-Augmentation Training")
    print(f"Base model : {weight}")
    print(f"Data yaml  : {DATA_YAML}")
    print("Augmentation : OFF")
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
        name="06_train_yolo26s_noAug",
        exist_ok=False,
        pretrained=True,
        patience=15,
        save=True,
        plots=True,
        val=True,
        **NO_AUG_ARGS,
    )

    print("\nBest weight:")
    print(PROJECT_ROOT / "runs/detect/06_train_yolo26s_noAug/weights/best.pt")


if __name__ == "__main__":
    main()
