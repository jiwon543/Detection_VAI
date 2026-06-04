import argparse
import random
import shutil
from pathlib import Path
from collections import Counter

import yaml
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
import fiftyone.utils.huggingface as fouh


# ============================================================
# Final class definition
# >> python scripts\01_build_road_mix_dataset.py --clean --bdd_max_images 0 --coco_max_images 0 --strict_classes
# train 클래스는 BDD100K HF subset에서 객체 수가 15개뿐이라 제외
# ============================================================

FINAL_NAMES = [
    "bike",
    "bus",
    "car",
    "motor",
    "person",
    "rider",
    "traffic light",
    "traffic sign",
    "truck",
]

FINAL_NAME_TO_ID = {name: i for i, name in enumerate(FINAL_NAMES)}


# ============================================================
# Label alias mapping
# BDD100K HF raw label:
# bicycle    -> bike
# motorcycle -> motor
# pedestrian -> person
# ============================================================

ALIASES = {
    "bicycle": "bike",
    "bike": "bike",

    "bus": "bus",
    "car": "car",

    "motorcycle": "motor",
    "motor": "motor",

    "pedestrian": "person",
    "person": "person",

    "rider": "rider",

    "traffic light": "traffic light",
    "traffic_light": "traffic light",
    "trafficlight": "traffic light",

    "traffic sign": "traffic sign",
    "traffic_sign": "traffic sign",
    "trafficsign": "traffic sign",
    "stop sign": "traffic sign",

    "truck": "truck",

    # train은 최종 학습 클래스에서 제외
    "train": "train",
}


# ============================================================
# COCO category_id -> final class name
# COCO 7: train 은 제외
# ============================================================

COCO_ID_TO_FINAL_NAME = {
    1: "person",
    2: "bike",
    3: "car",
    4: "motor",
    6: "bus",
    8: "truck",
    10: "traffic light",
    13: "traffic sign",
}


def normalize_label(label):
    label = str(label).strip().lower()
    return ALIASES.get(label, label)


def make_dirs(out_root: Path):
    for split in ["train", "val", "test"]:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def choose_split(rng, train_ratio, val_ratio):
    r = rng.random()

    if r < train_ratio:
        return "train"
    elif r < train_ratio + val_ratio:
        return "val"
    else:
        return "test"


def fo_bbox_to_yolo(bbox):
    """
    FiftyOne detection bounding_box format:
    [top_left_x, top_left_y, width, height]
    normalized to [0, 1]
    """
    x, y, w, h = map(float, bbox)

    if w <= 0 or h <= 0:
        return None

    xc = x + w / 2.0
    yc = y + h / 2.0

    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
        return None

    return xc, yc, w, h


def coco_bbox_to_yolo(bbox, img_w, img_h):
    """
    COCO bbox format:
    [x_min, y_min, width, height]
    absolute pixel coordinate
    """
    x, y, w, h = map(float, bbox)

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 1 or bh <= 1:
        return None

    xc = (x1 + bw / 2.0) / img_w
    yc = (y1 + bh / 2.0) / img_h
    wn = bw / img_w
    hn = bh / img_h

    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < wn <= 1 and 0 < hn <= 1):
        return None

    return xc, yc, wn, hn


def scan_fo_classes(dataset):
    counter = Counter()

    print("\n[BDD] Scanning classes...")

    for sample in tqdm(dataset):
        if not sample.has_field("detections"):
            continue

        detections = sample["detections"]

        if detections is None:
            continue

        for det in detections.detections:
            label = normalize_label(det.label)
            counter[label] += 1

    print("\n[BDD class count: 9 target classes]")
    for name in FINAL_NAMES:
        print(f"{name:14s}: {counter[name]}")

    if counter["train"] > 0:
        print(f"{'train(excluded)':14s}: {counter['train']}")

    missing = [name for name in FINAL_NAMES if counter[name] == 0]

    if missing:
        print("\n[WARNING] Missing classes:")
        for m in missing:
            print("-", m)
    else:
        print("\n[OK] 9 target classes all exist.")

    return counter, missing


def export_bdd_fo(dataset, out_root: Path, rng, args):
    samples = list(dataset)
    rng.shuffle(samples)

    if args.bdd_max_images > 0:
        samples = samples[:args.bdd_max_images]

    image_counts = Counter()
    class_counts = Counter()
    saved = 0

    print(f"\n[BDD] Exporting {len(samples)} samples...")

    for sample in tqdm(samples):
        if not sample.has_field("detections"):
            continue

        detections = sample["detections"]

        if detections is None:
            continue

        src_img = Path(sample.filepath)

        if not src_img.exists():
            continue

        yolo_lines = []
        local_counter = Counter()

        for det in detections.detections:
            label = normalize_label(det.label)

            # train 포함, 최종 클래스에 없는 label은 무시
            if label not in FINAL_NAME_TO_ID:
                continue

            yolo_box = fo_bbox_to_yolo(det.bounding_box)

            if yolo_box is None:
                continue

            cls_id = FINAL_NAME_TO_ID[label]
            x, y, w, h = yolo_box

            yolo_lines.append(
                f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )
            local_counter[label] += 1

        if not yolo_lines:
            continue

        dst_split = choose_split(rng, args.train_ratio, args.val_ratio)

        stem = f"bdd_{dst_split}_{saved:07d}"
        dst_img = out_root / "images" / dst_split / f"{stem}.jpg"
        dst_lbl = out_root / "labels" / dst_split / f"{stem}.txt"

        # BDD 이미지는 이미 로컬에 있으므로 재저장하지 않고 복사
        # PIL convert/save보다 훨씬 빠름
        try:
            shutil.copy2(src_img, dst_img)
        except Exception:
            continue

        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        image_counts[dst_split] += 1
        class_counts.update(local_counter)
        saved += 1

    print(f"[BDD] saved images: {saved}")
    return image_counts, class_counts


def export_coco(out_root: Path, rng, args):
    print(f"\n[COCO] Loading detection-datasets/coco split={args.coco_split}...")
    dataset = load_dataset("detection-datasets/coco", split=args.coco_split)

    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    if args.coco_max_images > 0:
        indices = indices[:args.coco_max_images]

    image_counts = Counter()
    class_counts = Counter()
    saved = 0

    print(f"[COCO] Exporting {len(indices)} samples...")

    for idx in tqdm(indices):
        sample = dataset[idx]

        image = sample["image"]
        image = image.convert("RGB")

        img_w, img_h = image.size
        objects = sample["objects"]

        yolo_lines = []
        local_counter = Counter()

        for cat_id, bbox in zip(objects["category"], objects["bbox"]):
            if cat_id not in COCO_ID_TO_FINAL_NAME:
                continue

            final_name = COCO_ID_TO_FINAL_NAME[cat_id]
            final_id = FINAL_NAME_TO_ID[final_name]

            yolo_box = coco_bbox_to_yolo(bbox, img_w, img_h)

            if yolo_box is None:
                continue

            x, y, w, h = yolo_box

            yolo_lines.append(
                f"{final_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )
            local_counter[final_name] += 1

        if not yolo_lines:
            continue

        dst_split = choose_split(rng, args.train_ratio, args.val_ratio)

        stem = f"coco_{dst_split}_{saved:07d}"
        dst_img = out_root / "images" / dst_split / f"{stem}.jpg"
        dst_lbl = out_root / "labels" / dst_split / f"{stem}.txt"

        image.save(dst_img, quality=95)

        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        image_counts[dst_split] += 1
        class_counts.update(local_counter)
        saved += 1

    print(f"[COCO] saved images: {saved}")
    return image_counts, class_counts


def write_data_yaml(out_root: Path):
    data = {
        "path": str(out_root.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(FINAL_NAMES),
        "names": {i: name for i, name in enumerate(FINAL_NAMES)},
    }

    with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"\n[data.yaml] created: {out_root / 'data.yaml'}")


def recount_images(out_root: Path):
    counts = Counter()

    for split in ["train", "val", "test"]:
        counts[split] = len(list((out_root / "images" / split).glob("*.*")))

    return counts


def print_summary(image_counts, class_counts):
    print("\n==============================")
    print("Dataset Build Summary")
    print("==============================")

    print("\n[Image counts]")
    for split in ["train", "val", "test"]:
        print(f"{split:5s}: {image_counts[split]}")

    print("\n[Object counts]")
    for name in FINAL_NAMES:
        print(f"{name:14s}: {class_counts[name]}")

    print("==============================\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--out_root", type=str, default="dataset/road_mix_coco")
    parser.add_argument("--bdd_name", type=str, default="dgural/bdd100k")

    parser.add_argument(
        "--bdd_max_images",
        type=int,
        default=0,
        help="0이면 BDD100K HF subset 전체 사용",
    )
    parser.add_argument(
        "--coco_split",
        type=str,
        default="val",
    )
    parser.add_argument(
        "--coco_max_images",
        type=int,
        default=0,
        help="0이면 COCO split 전체 사용",
    )

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--check_only", action="store_true")
    parser.add_argument("--strict_classes", action="store_true")

    args = parser.parse_args()

    out_root = Path(args.out_root)

    print("\nFinal class order:")
    for i, name in enumerate(FINAL_NAMES):
        print(f"{i}: {name}")

    print(f"\n[BDD] Loading FiftyOne dataset from Hugging Face: {args.bdd_name}")
    bdd_dataset = fouh.load_from_hub(args.bdd_name)

    print("[BDD] Loaded")
    print("Num samples:", len(bdd_dataset))
    print("Fields:", list(bdd_dataset.get_field_schema().keys()))

    _, missing = scan_fo_classes(bdd_dataset)

    if args.strict_classes and missing:
        raise RuntimeError(f"필수 클래스가 누락됨: {missing}")

    if args.check_only:
        print("\ncheck_only=True. Export skipped.")
        return

    if args.clean and out_root.exists():
        print(f"기존 output 삭제: {out_root}")
        shutil.rmtree(out_root)

    make_dirs(out_root)

    rng = random.Random(args.seed)

    total_image_counts = Counter()
    total_class_counts = Counter()

    bdd_img_counts, bdd_cls_counts = export_bdd_fo(
        dataset=bdd_dataset,
        out_root=out_root,
        rng=rng,
        args=args,
    )

    total_image_counts.update(bdd_img_counts)
    total_class_counts.update(bdd_cls_counts)

    coco_img_counts, coco_cls_counts = export_coco(
        out_root=out_root,
        rng=rng,
        args=args,
    )

    total_image_counts.update(coco_img_counts)
    total_class_counts.update(coco_cls_counts)

    total_image_counts = recount_images(out_root)

    write_data_yaml(out_root)
    print_summary(total_image_counts, total_class_counts)

    print("완료.")
    print(f"최종 데이터셋 경로: {out_root}")
    print(f"학습용 yaml: {out_root / 'data.yaml'}")


if __name__ == "__main__":
    main()