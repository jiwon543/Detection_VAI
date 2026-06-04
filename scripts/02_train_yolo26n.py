from pathlib import Path
import os

from ultralytics import YOLO


# ============================================================
# 프로젝트 루트
# - 이 파일이 scripts/ 안에 있다고 가정
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def find_yolo_weight():
    candidates = [
        PROJECT_ROOT / "yolov10n.pt",
        PROJECT_ROOT / "models/yolov10n.pt",
        PROJECT_ROOT / "yolov10n_1.pt",
        PROJECT_ROOT / "models/yolov10n_1.pt",

        # 혹시 파일명을 yolo10n으로 저장해둔 경우까지 대비
        PROJECT_ROOT / "yolo10n.pt",
        PROJECT_ROOT / "models/yolo10n.pt",
    ]

    for p in candidates:
        if p.exists():
            return str(p)

    # 로컬에 없으면 Ultralytics가 자동 다운로드 시도
    return "yolov10n.pt"


def main():
    data_yaml = PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml"
    weight = find_yolo_weight()

    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    print("====================================")
    print("YOLOv10n Training Start")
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
        batch=16,
        device=0,
        workers=0,
        project=str(PROJECT_ROOT / "runs"),
        name="04_yolov10n_road_mix_vzc",
        pretrained=True,
        patience=15,
        save=True,
        plots=True,
        val=True,
    )

    print("\n====================================")
    print("YOLOv10n Training Finished")
    print("Best weight:")
    print(PROJECT_ROOT / "runs/detect/04_yolov10n_road_mix_vzc/weights/best.pt")
    print("====================================")


if __name__ == "__main__":
    main()