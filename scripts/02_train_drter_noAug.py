from pathlib import Path
import os

from ultralytics import RTDETR


# ============================================================
# 프로젝트 루트
# - 이 파일이 scripts/ 안에 있다고 가정
# - 예: project/scripts/06_train_rtdetr_noAug.py
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


# ============================================================
# Dataset
# ============================================================
DATA_YAML = PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml"


# ============================================================
# RT-DETR-L pretrained weight
# ============================================================
WEIGHT_CANDIDATES = [
    PROJECT_ROOT / "models/rtdetr-l.pt",
    PROJECT_ROOT / "rtdetr-l.pt",
]


def find_rtdetr_weight():
    for p in WEIGHT_CANDIDATES:
        if p.exists():
            return str(p)

    # 로컬에 없으면 Ultralytics가 자동 다운로드 시도
    return "rtdetr-l.pt"


# ============================================================
# No-Augmentation settings
# ============================================================
NO_AUG_ARGS = dict(
    # ----------------------------
    # Color augmentation OFF
    # ----------------------------
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,

    # ----------------------------
    # Geometric augmentation OFF
    # ----------------------------
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,

    # ----------------------------
    # Flip OFF
    # ----------------------------
    flipud=0.0,
    fliplr=0.0,

    # ----------------------------
    # Composite augmentation OFF
    # ----------------------------
    mosaic=0.0,
    mixup=0.0,
    cutmix=0.0,
    copy_paste=0.0,

    # ----------------------------
    # Other augmentation OFF
    # ----------------------------
    bgr=0.0,
    erasing=0.0,
    auto_augment=None,

    # mosaic를 0으로 껐으므로 의미는 거의 없지만 명시
    close_mosaic=0,
)


def main():
    weight = find_rtdetr_weight()

    print("====================================")
    print("RT-DETR-L No-Augmentation Training Start")
    print("====================================")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Base model   : {weight}")
    print(f"Data yaml    : {DATA_YAML}")
    print("Classes      : 9")
    print("Augmentation : OFF")
    print("====================================")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"DATA_YAML not found: {DATA_YAML}")

    model = RTDETR(weight)

    results = model.train(
        data=str(DATA_YAML),

        # ====================================================
        # Training settings
        # ====================================================
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,

        # ====================================================
        # Output path
        # 최종 저장:
        # runs/detect/06_train_rtdetr_noAug/weights/best.pt
        # ====================================================
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="06_train_rtdetr_noAug",
        exist_ok=False,

        # ====================================================
        # Basic options
        # ====================================================
        patience=15,
        save=True,
        plots=True,
        val=True,

        # ====================================================
        # 진짜 augmentation OFF
        # ====================================================
        **NO_AUG_ARGS,
    )

    print("\n====================================")
    print("RT-DETR-L No-Augmentation Training Finished")
    print("Best weight:")
    print(PROJECT_ROOT / "runs/detect/06_train_rtdetr_noAug/weights/best.pt")
    print("====================================")

    return results


if __name__ == "__main__":
    main()