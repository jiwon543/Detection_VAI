"""baseline 26n vs 오프라인-증강 26n 비교 (test@512, per-class recall 포함)."""
import os
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = "dataset/road_mix_vzc/data.yaml"   # 평가는 원본 test (증강 미포함)
NAMES = ["bike", "bus", "car", "motor", "person",
         "rider", "traffic light", "traffic sign", "truck"]

MODELS = {
    "baseline_26n": "runs/detect/runs/02_yolo26n_road_mix_vzc/weights/best.pt",
    "offaug_26n":   "runs/detect/06_yolo26n_offaug/weights/best.pt",
}


def per_class(metrics):
    """returns dict cls_name -> (P, R, mAP50)"""
    box = metrics.box
    out = {}
    for i, c in enumerate(box.ap_class_index):
        out[NAMES[c]] = (float(box.p[i]), float(box.r[i]), float(box.ap50[i]))
    return out


def main():
    os.chdir(ROOT)
    results = {}
    for tag, w in MODELS.items():
        if not (ROOT / w).exists():
            print(f"[SKIP] {tag}: {w} 없음")
            continue
        m = YOLO(w)
        r = m.val(data=DATA, split="test", imgsz=512, batch=1, device=0,
                  workers=0, verbose=False, plots=False, save_json=False)
        results[tag] = {
            "overall": (float(r.box.mp), float(r.box.mr), float(r.box.map50), float(r.box.map)),
            "per_class": per_class(r),
        }

    print("\n================ OVERALL (test@512) ================")
    print(f"{'model':<16}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>10}")
    for tag, d in results.items():
        p, rec, m50, m = d["overall"]
        print(f"{tag:<16}{p:>8.3f}{rec:>8.3f}{m50:>9.3f}{m:>10.3f}")

    print("\n========== per-class RECALL (소수 클래스 집중) ==========")
    focus = ["bike", "motor", "rider", "bus", "truck", "person", "car",
             "traffic light", "traffic sign"]
    header = f"{'class':<15}" + "".join(f"{t:>16}" for t in results)
    print(header)
    for cname in focus:
        row = f"{cname:<15}"
        for t in results:
            pc = results[t]["per_class"].get(cname)
            row += f"{(pc[1] if pc else 0):>16.3f}"
        print(row)

    print("\n========== per-class mAP50 ==========")
    print(header)
    for cname in focus:
        row = f"{cname:<15}"
        for t in results:
            pc = results[t]["per_class"].get(cname)
            row += f"{(pc[2] if pc else 0):>16.3f}"
        print(row)


if __name__ == "__main__":
    main()
