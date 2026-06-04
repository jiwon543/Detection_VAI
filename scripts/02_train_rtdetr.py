from pathlib import Path
from ultralytics import RTDETR


DATA_YAML = "dataset/road_mix_vzc/data.yaml"

# RT-DETR pretrained weight
# 인터넷 연결되어 있으면 자동 다운로드됨
# 로컬에 받아두고 싶으면 models/rtdetr-l.pt에 넣으면 됨
WEIGHT_CANDIDATES = [
    Path("models/rtdetr-l.pt"),
    Path("rtdetr-l.pt"),
]


def find_rtdetr_weight():
    for p in WEIGHT_CANDIDATES:
        if p.exists():
            return str(p)

    # 없으면 Ultralytics가 자동 다운로드 시도
    return "rtdetr-l.pt"


def main():
    weight = find_rtdetr_weight()

    print("====================================")
    print("RT-DETR Training Start")
    print("====================================")
    print(f"Base model : {weight}")
    print(f"Data yaml  : {DATA_YAML}")
    print("Classes    : 9")
    print("====================================")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(f"DATA_YAML not found: {DATA_YAML}")

    model = RTDETR(weight)

    model.train(
        data=DATA_YAML,
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        project="runs",
        name="03_rtdetr_l_road_mix_vzc",
        patience=15,
        save=True,
        plots=True,
        val=True,
    )

    print("\n====================================")
    print("RT-DETR Training Finished")
    print("Best weight:")
    print("runs/03_rtdetr_l_road_mix_vzc/weights/best.pt")
    print("====================================")


if __name__ == "__main__":
    main()