from pathlib import Path
import os

# ============================================================
# 프로젝트 루트
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


# ============================================================
# 학습할 모델 선택
# ============================================================
# "yolo"   -> YOLO26n augmented training
# "rtdetr" -> RT-DETR-L augmented training
# 이 한 줄만 바꿔서 두 번 돌리면 됨.
MODEL_TYPE = "rtdetr"


# ============================================================
# Path settings
# ============================================================

DATA_YAML = str(PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml")

TRAIN_PROJECT = PROJECT_ROOT / "runs/detect/runs"

MODEL_CONFIGS = {
    "yolo": {
        "weights": "yolo26n.pt",
        "name": "04_yolo26n_road_mix_vzc_aug",
        "epochs": 100,
        "batch": 16,
    },
    "rtdetr": {
        "weights": "rtdetr-l.pt",
        "name": "04_rtdetr_l_road_mix_vzc_aug",
        "epochs": 100,
        "batch": 1,
    },
}


# ============================================================
# Training settings
# ============================================================

IMG_SIZE = 512
DEVICE = 0

# Windows에서는 workers=0이 제일 안전함
WORKERS = 0

# ============================================================
# Augmentation settings
# ============================================================
# 너무 과하게 주면 traffic light/sign 같은 작은 객체가 망가질 수 있어서
# 일단 moderate augmentation으로 시작
# ============================================================

AUGMENT_CONFIG = {
    # Color augmentation
    "hsv_h": 0.015,
    "hsv_s": 0.50,
    "hsv_v": 0.30,

    # Geometric augmentation
    "degrees": 3.0,
    "translate": 0.08,
    "scale": 0.35,
    "shear": 1.0,
    "perspective": 0.0005,

    # Flip
    "fliplr": 0.5,
    "flipud": 0.0,

    # Object detection augmentation
    "mosaic": 0.5,
    "mixup": 0.05,
    "copy_paste": 0.0,

    # 마지막 epoch 구간에서는 mosaic/mixup 계열을 꺼서
    # 실제 이미지 분포에 맞게 fine-tuning
    "close_mosaic": 10,
}


# ============================================================
# Model loader
# ============================================================

def load_model(model_type, weights):
    if model_type == "yolo":
        from ultralytics import YOLO
        print(f"[INFO] Loading YOLO model: {weights}")
        return YOLO(weights)

    if model_type == "rtdetr":
        from ultralytics import RTDETR
        print(f"[INFO] Loading RT-DETR model: {weights}")
        return RTDETR(weights)

    raise ValueError(f"Unknown MODEL_TYPE: {model_type}")


# ============================================================
# Main
# ============================================================

def main():
    if MODEL_TYPE not in MODEL_CONFIGS:
        raise ValueError(
            f"MODEL_TYPE='{MODEL_TYPE}' is invalid. "
            f"Use one of: {list(MODEL_CONFIGS.keys())}"
        )

    cfg = MODEL_CONFIGS[MODEL_TYPE]

    print("====================================")
    print(f"{MODEL_TYPE.upper()} Augmented Training Start")
    print("====================================")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Data         : {DATA_YAML}")
    print(f"Weights      : {cfg['weights']}")
    print(f"Run name     : {cfg['name']}")
    print(f"Image size   : {IMG_SIZE}")
    print(f"Epochs       : {cfg['epochs']}")
    print(f"Batch        : {cfg['batch']}")
    print(f"Device       : {DEVICE}")
    print(f"Workers      : {WORKERS}")
    print("====================================")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(f"DATA_YAML not found: {DATA_YAML}")

    model = load_model(MODEL_TYPE, cfg["weights"])

    results = model.train(
        data=DATA_YAML,
        imgsz=IMG_SIZE,
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        device=DEVICE,
        workers=WORKERS,
        project=str(TRAIN_PROJECT),
        name=cfg["name"],
        exist_ok=False,
        plots=True,
        amp=True,
        patience=30,
        optimizer="auto",
        cos_lr=True,
        **AUGMENT_CONFIG,
    )

    best_path = TRAIN_PROJECT / cfg["name"] / "weights" / "best.pt"
    last_path = TRAIN_PROJECT / cfg["name"] / "weights" / "last.pt"

    print("\n====================================")
    print("Training Finished")
    print("====================================")
    print(f"Best model: {best_path}")
    print(f"Last model: {last_path}")
    print("====================================")

    return results


if __name__ == "__main__":
    main()