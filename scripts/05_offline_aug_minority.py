"""소수 클래스(motor·rider·bike) 오프라인 증강.

원본 train(images/train, labels/train)은 건드리지 않고,
소수 클래스가 포함된 이미지만 골라 K배 증강 복제본을 별도 폴더에 저장한다.
그 후 data_aug.yaml(train = [원본 train, 증강 train], val/test = 원본)을 생성.

사용:
    py -3.13 scripts/05_offline_aug_minority.py            # 기본 K=4, rare=motor,rider,bike
    py -3.13 scripts/05_offline_aug_minority.py --k 6
"""
import argparse
import os
from collections import Counter
from pathlib import Path

import cv2
import yaml
import albumentations as A

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

SRC = PROJECT_ROOT / "dataset" / "road_mix_vzc"
SRC_IMG = SRC / "images" / "train"
SRC_LBL = SRC / "labels" / "train"

OUT = PROJECT_ROOT / "dataset" / "aug_minority"
OUT_IMG = OUT / "images" / "train"
OUT_LBL = OUT / "labels" / "train"

NAMES = ["bike", "bus", "car", "motor", "person",
         "rider", "traffic light", "traffic sign", "truck"]

# 기본 소수 클래스: bike(0), motor(3), rider(5)
DEFAULT_RARE = [0, 3, 5]


def build_pipeline():
    # 기하 변형은 약하게 (bbox 유효성 유지) + 색/감마로 다양성 확보
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent=(-0.06, 0.06),
                scale=(0.9, 1.1),
                rotate=(-7, 7),
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=12, p=0.4),
            A.RandomGamma(gamma_limit=(85, 115), p=0.3),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.35,
        ),
    )


def read_label(path: Path):
    boxes, labels = [], []
    if not path.exists():
        return boxes, labels
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split()
        if len(p) != 5:
            continue
        cls = int(float(p[0]))
        xc, yc, w, h = map(float, p[1:])
        boxes.append([xc, yc, w, h])
        labels.append(cls)
    return boxes, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="소수 이미지당 증강 복제본 수")
    ap.add_argument("--rare", type=int, nargs="*", default=DEFAULT_RARE)
    ap.add_argument("--clean", action="store_true", help="기존 aug 폴더 삭제 후 재생성")
    args = ap.parse_args()

    rare = set(args.rare)
    print("Rare classes:", [NAMES[i] for i in sorted(rare)], "| K =", args.k)

    if args.clean and OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_LBL.mkdir(parents=True, exist_ok=True)

    pipe = build_pipeline()

    img_paths = sorted([p for p in SRC_IMG.glob("*.*")
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png")])

    rare_imgs = 0
    made = 0
    new_inst = Counter()

    for img_path in img_paths:
        lbl_path = SRC_LBL / f"{img_path.stem}.txt"
        boxes, labels = read_label(lbl_path)
        if not boxes:
            continue
        if not (set(labels) & rare):
            continue  # 소수 클래스 없는 이미지는 건너뜀

        rare_imgs += 1
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        for k in range(args.k):
            try:
                t = pipe(image=img, bboxes=boxes, class_labels=labels)
            except Exception:
                continue
            tb, tl = t["bboxes"], t["class_labels"]
            if not tb:
                continue

            stem = f"aug_{img_path.stem}_{k}"
            out_img = OUT_IMG / f"{stem}.jpg"
            out_lbl = OUT_LBL / f"{stem}.txt"

            cv2.imwrite(str(out_img), cv2.cvtColor(t["image"], cv2.COLOR_RGB2BGR))
            lines = []
            for (xc, yc, w, h), cls in zip(tb, tl):
                lines.append(f"{int(cls)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                new_inst[int(cls)] += 1
            out_lbl.write_text("\n".join(lines), encoding="utf-8")
            made += 1

    # data_aug.yaml: train = [원본, 증강], val/test = 원본
    data_aug = {
        "path": str(SRC.resolve()).replace("\\", "/"),
        "train": [
            str((SRC_IMG).resolve()).replace("\\", "/"),
            str((OUT_IMG).resolve()).replace("\\", "/"),
        ],
        "val": "images/val",
        "test": "images/test",
        "nc": len(NAMES),
        "names": {i: n for i, n in enumerate(NAMES)},
    }
    yaml_path = SRC / "data_aug.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_aug, f, sort_keys=False, allow_unicode=True)

    print("\n==============================")
    print(f"소수 클래스 포함 원본 이미지 : {rare_imgs}")
    print(f"생성된 증강 이미지         : {made}")
    print("증강으로 추가된 인스턴스 수:")
    for i in sorted(new_inst, key=lambda c: -new_inst[c]):
        print(f"  {NAMES[i]:14s}: +{new_inst[i]}")
    print(f"data_aug.yaml: {yaml_path}")
    print("==============================")


if __name__ == "__main__":
    main()
