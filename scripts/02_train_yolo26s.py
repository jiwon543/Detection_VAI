from pathlib import Path
import os

from ultralytics import YOLO


# ============================================================
# 프로젝트 루트
# - 이 파일이 scripts/ 안에 있다고 가정
# - 예: VAIFinalProject/scripts/02_train_yolo26s.py
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def find_yolo26s_weight():
    """
    진짜 YOLO26s 사전학습 가중치를 찾는다.
    로컬에 없으면 Ultralytics가 'yolo26s.pt'를 자동 다운로드한다.

    ※ 과거 02_train_yolo26l.py는 fallback이 'yolo26l.pt'였던 탓에
      yolo26s.pt가 없으면 yolo26l을 로드해 'yolo26s' 폴더에 저장하는
      라벨링 버그가 있었음. 여기서는 반드시 s로 fallback한다.
    """
    candidates = [
        PROJECT_ROOT / "yolo26s.pt",
        PROJECT_ROOT / "models/yolo26s.pt",
    ]

    for p in candidates:
        if p.exists():
            return str(p)

    # 로컬에 없으면 Ultralytics가 진짜 yolo26s를 자동 다운로드
    return "yolo26s.pt"


def main():
    data_yaml = PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml"
    weight = find_yolo26s_weight()

    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    print("====================================")
    print("YOLO26s Training Start (real s, not l)")
    print("====================================")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Base model   : {weight}")
    print(f"Data yaml    : {data_yaml}")
    print("Classes      : 9")
    print("====================================")

    model = YOLO(weight)

    # 26n 학습과 동일 조건(batch 16 / imgsz 640 / epochs 50 / 기본 aug)
    # → 26n vs 26s 비교가 모델 크기 외 통제변인 일치
    model.train(
        data=str(data_yaml),
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        project=str(PROJECT_ROOT / "runs"),
        name="05_yolo26s_real_road_mix_vzc",
        pretrained=True,
        patience=15,
        save=True,
        plots=True,
        val=True,
    )

    print("\n====================================")
    print("YOLO26s Training Finished")
    print("Best weight:")
    print(PROJECT_ROOT / "runs/05_yolo26s_real_road_mix_vzc/weights/best.pt")
    print("====================================")


if __name__ == "__main__":
    main()
