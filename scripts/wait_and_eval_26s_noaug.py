"""26s noAug 학습 완료를 기다렸다가 test@512 평가까지 자동 수행.
WSL과 무관한 독립 Windows 프로세스로 실행 → 세션 끊겨도 평가까지 완주.
결과: z_others/yolo26s_noaug_eval.txt
"""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "train_yolo26s_noAug.log"
BEST = ROOT / "runs/detect/06_train_yolo26s_noAug/weights/best.pt"
OUT = ROOT / "z_others" / "yolo26s_noaug_eval.txt"
DATA = "dataset/road_mix_vzc/data.yaml"


def training_done():
    try:
        txt = LOG.read_text(errors="ignore")
    except Exception:
        txt = ""
    return ("epochs completed" in txt or "Results saved to" in txt) and BEST.exists()


def main():
    os.chdir(ROOT)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("STATUS: 학습 완료 대기 중...\n", encoding="utf-8")

    deadline = time.time() + 8 * 3600
    while not training_done():
        if time.time() > deadline:
            OUT.write_text("TIMEOUT: 8시간 내 학습 미완료\n", encoding="utf-8")
            return
        time.sleep(60)

    time.sleep(25)  # best.pt 마무리 대기
    OUT.write_text("STATUS: 평가 실행 중...\n", encoding="utf-8")

    from ultralytics import YOLO
    m = YOLO(str(BEST))
    r = m.val(data=DATA, split="test", imgsz=512, batch=1, device=0,
              workers=0, verbose=False, plots=False, save_json=False)

    res = (
        "==== YOLO26s Augmentation Ablation (test@512) ====\n"
        f"noAug : P={r.box.mp:.4f}  R={r.box.mr:.4f}  "
        f"mAP50={r.box.map50:.4f}  mAP50-95={r.box.map:.4f}\n"
        "augON : (참고) mAP50=0.473  [runs/05_yolo26s_real_road_mix_vzc]\n"
        f"Δ mAP50 (augON - noAug) = {0.473 - float(r.box.map50):+.4f}\n"
        "DONE\n"
    )
    OUT.write_text(res, encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
