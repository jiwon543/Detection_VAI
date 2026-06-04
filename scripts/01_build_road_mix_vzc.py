import argparse
import json
import random
import shutil
from pathlib import Path
from collections import Counter, defaultdict

import yaml
from tqdm import tqdm
from PIL import Image

import fiftyone.utils.huggingface as fouh
from huggingface_hub import hf_hub_download


# ============================================================
# Final classes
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

TRAFFIC_LIGHT_CLASS_ID = FINAL_NAME_TO_ID["traffic light"]


# ============================================================
# BDD100K label mapping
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

    # excluded
    "train": "train",
}


VZC_REPO_ID = "vzc-research-chapter/vzc-traffic-light-dataset"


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
    FiftyOne detection bbox:
    [top_left_x, top_left_y, width, height], normalized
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
    COCO bbox:
    [x_min, y_min, width, height], absolute pixel coordinate
    """
    x, y, w, h = map(float, bbox)

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(img_w), x + w)
    y2 = min(float(img_h), y + h)

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 0 or bh <= 0:
        return None

    xc = (x1 + bw / 2.0) / img_w
    yc = (y1 + bh / 2.0) / img_h
    wn = bw / img_w
    hn = bh / img_h

    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < wn <= 1 and 0 < hn <= 1):
        return None

    return xc, yc, wn, hn


def scan_bdd_classes(dataset):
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

    print("\n[BDD class count]")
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
        print("\n[OK] BDD 9 target classes all exist.")

    return counter, missing


def export_bdd(dataset, out_root: Path, rng, args):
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
        dst_img = out_root / "images" / dst_split / f"{stem}{src_img.suffix.lower()}"
        dst_lbl = out_root / "labels" / dst_split / f"{stem}.txt"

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


def download_vzc_json(raw_dir: Path, filename: str):
    path = hf_hub_download(
        repo_id=VZC_REPO_ID,
        repo_type="dataset",
        filename=f"labels/{filename}",
        local_dir=str(raw_dir),
    )
    return Path(path)


def load_vzc_coco_json(json_path: Path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def download_vzc_image(raw_dir: Path, file_name: str):
    """
    file_name example:
    img/86bef475-003b-498b-ace9-6a8f5d6e218a_270.png
    """
    path = hf_hub_download(
        repo_id=VZC_REPO_ID,
        repo_type="dataset",
        filename=file_name,
        local_dir=str(raw_dir),
    )
    return Path(path)


def group_annotations_by_image(coco_data):
    grouped = defaultdict(list)

    for ann in coco_data.get("annotations", []):
        grouped[ann["image_id"]].append(ann)

    return grouped


def export_vzc_split(coco_data, source_split_name, out_root: Path, raw_dir: Path, rng, args):
    """
    VZC:
    - train_v1.json: train/val로 재분할
    - test_v1.json : test로 고정
    모든 category는 traffic light로 통합
    """
    images = coco_data.get("images", [])
    anns_by_img = group_annotations_by_image(coco_data)

    if source_split_name == "train":
        rng.shuffle(images)

        if args.vzc_max_images > 0:
            images = images[:args.vzc_max_images]

    elif source_split_name == "test":
        if args.vzc_test_max_images > 0:
            images = images[:args.vzc_test_max_images]

    image_counts = Counter()
    class_counts = Counter()
    saved = 0

    print(f"\n[VZC] Exporting {source_split_name} split: {len(images)} images...")

    for img_info in tqdm(images):
        image_id = img_info["id"]
        file_name = img_info["file_name"]
        img_w = int(img_info["width"])
        img_h = int(img_info["height"])

        annotations = anns_by_img.get(image_id, [])

        yolo_lines = []

        for ann in annotations:
            bbox = ann.get("bbox", None)

            if bbox is None:
                continue

            yolo_box = coco_bbox_to_yolo(bbox, img_w, img_h)

            if yolo_box is None:
                continue

            x, y, w, h = yolo_box

            yolo_lines.append(
                f"{TRAFFIC_LIGHT_CLASS_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )

        if not yolo_lines:
            continue

        if source_split_name == "train":
            # VZC train set을 train/val로 분할
            r = rng.random()
            if r < args.vzc_train_to_train_ratio:
                dst_split = "train"
            else:
                dst_split = "val"
        else:
            # VZC test set은 최종 test로 고정
            dst_split = "test"

        try:
            src_img = download_vzc_image(raw_dir, file_name)
        except Exception as e:
            print(f"[WARN] Failed to download image: {file_name} / {e}")
            continue

        suffix = Path(file_name).suffix.lower()
        stem = f"vzc_{dst_split}_{source_split_name}_{saved:07d}"

        dst_img = out_root / "images" / dst_split / f"{stem}{suffix}"
        dst_lbl = out_root / "labels" / dst_split / f"{stem}.txt"

        try:
            shutil.copy2(src_img, dst_img)
        except Exception:
            continue

        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        image_counts[dst_split] += 1
        class_counts["traffic light"] += len(yolo_lines)
        saved += 1

    print(f"[VZC] saved images from {source_split_name}: {saved}")

    return image_counts, class_counts


def export_vzc(out_root: Path, raw_dir: Path, rng, args):
    print("\n[VZC] Downloading JSON annotations...")

    train_json_path = download_vzc_json(raw_dir, "train_v1.json")
    test_json_path = download_vzc_json(raw_dir, "test_v1.json")

    print("train json:", train_json_path)
    print("test json :", test_json_path)

    train_data = load_vzc_coco_json(train_json_path)
    test_data = load_vzc_coco_json(test_json_path)

    total_image_counts = Counter()
    total_class_counts = Counter()

    train_img_counts, train_cls_counts = export_vzc_split(
        coco_data=train_data,
        source_split_name="train",
        out_root=out_root,
        raw_dir=raw_dir,
        rng=rng,
        args=args,
    )

    test_img_counts, test_cls_counts = export_vzc_split(
        coco_data=test_data,
        source_split_name="test",
        out_root=out_root,
        raw_dir=raw_dir,
        rng=rng,
        args=args,
    )

    total_image_counts.update(train_img_counts)
    total_image_counts.update(test_img_counts)

    total_class_counts.update(train_cls_counts)
    total_class_counts.update(test_cls_counts)

    return total_image_counts, total_class_counts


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

    parser.add_argument("--out_root", type=str, default="dataset/road_mix_vzc")
    parser.add_argument("--raw_vzc_dir", type=str, default="dataset/raw_vzc")

    parser.add_argument("--bdd_name", type=str, default="dgural/bdd100k")
    parser.add_argument(
        "--bdd_max_images",
        type=int,
        default=0,
        help="0이면 BDD100K HF subset 전체 사용",
    )

    parser.add_argument(
        "--vzc_max_images",
        type=int,
        default=0,
        help="0이면 VZC train 전체 사용",
    )
    parser.add_argument(
        "--vzc_test_max_images",
        type=int,
        default=0,
        help="0이면 VZC test 전체 사용",
    )

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)

    parser.add_argument(
        "--vzc_train_to_train_ratio",
        type=float,
        default=0.8,
        help="VZC train split 중 최종 train으로 보낼 비율. 나머지는 val.",
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--strict_classes", action="store_true")
    parser.add_argument("--check_only", action="store_true")

    args = parser.parse_args()

    out_root = Path(args.out_root)
    raw_vzc_dir = Path(args.raw_vzc_dir)
    raw_vzc_dir.mkdir(parents=True, exist_ok=True)

    print("\nFinal class order:")
    for i, name in enumerate(FINAL_NAMES):
        print(f"{i}: {name}")

    print(f"\n[BDD] Loading FiftyOne dataset from Hugging Face: {args.bdd_name}")
    bdd_dataset = fouh.load_from_hub(args.bdd_name)

    print("[BDD] Loaded")
    print("Num samples:", len(bdd_dataset))
    print("Fields:", list(bdd_dataset.get_field_schema().keys()))

    _, missing = scan_bdd_classes(bdd_dataset)

    if args.strict_classes and missing:
        raise RuntimeError(f"필수 BDD 클래스가 누락됨: {missing}")

    if args.check_only:
        print("\ncheck_only=True. Export skipped.")
        return

    if args.clean and out_root.exists():
        print(f"\n기존 output 삭제: {out_root}")
        shutil.rmtree(out_root)

    make_dirs(out_root)

    rng = random.Random(args.seed)

    total_image_counts = Counter()
    total_class_counts = Counter()

    bdd_img_counts, bdd_cls_counts = export_bdd(
        dataset=bdd_dataset,
        out_root=out_root,
        rng=rng,
        args=args,
    )

    total_image_counts.update(bdd_img_counts)
    total_class_counts.update(bdd_cls_counts)

    vzc_img_counts, vzc_cls_counts = export_vzc(
        out_root=out_root,
        raw_dir=raw_vzc_dir,
        rng=rng,
        args=args,
    )

    total_image_counts.update(vzc_img_counts)
    total_class_counts.update(vzc_cls_counts)

    total_image_counts = recount_images(out_root)

    write_data_yaml(out_root)
    print_summary(total_image_counts, total_class_counts)

    print("완료.")
    print(f"최종 데이터셋 경로: {out_root}")
    print(f"학습용 yaml: {out_root / 'data.yaml'}")


if __name__ == "__main__":
    main()