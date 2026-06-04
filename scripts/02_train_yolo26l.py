from pathlib import Path
import os

from ultralytics import YOLO


# ============================================================
# 프로젝트 루트
# - 이 파일이 scripts/ 안에 있다고 가정
# - 예: VAIFinalProject/scripts/02_train_yolo26l.py
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def find_yolo_weight():
    candidates = [
        PROJECT_ROOT / "yolo26l.pt",
        PROJECT_ROOT / "models/yolo26l.pt",
    ]

    for p in candidates:
        if p.exists():
            return str(p)

    # 로컬에 없으면 Ultralytics가 진짜 yolo26l 자동 다운로드
    return "yolo26l.pt"


def main():
    data_yaml = PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml"
    weight = find_yolo_weight()

    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    print("====================================")
    print("YOLO26l Training Start")
    print("====================================")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Base model   : {weight}")
    print(f"Data yaml    : {data_yaml}")
    print("Classes      : 9")
    print("====================================")

    model = YOLO(weight)

    model.train(
        data=str(data_yaml),
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        project=str(PROJECT_ROOT / "runs"),
        name="03_yolo26l_road_mix_vzc",
        pretrained=True,
        patience=15,
        save=True,
        plots=True,
        val=True,
    )

    print("\n====================================")
    print("YOLO26l Training Finished")
    print("Best weight:")
    print(PROJECT_ROOT / "runs/03_yolo26l_road_mix_vzc/weights/best.pt")
    print("====================================")


if __name__ == "__main__":
    main()