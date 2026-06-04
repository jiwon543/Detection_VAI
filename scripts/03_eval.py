from pathlib import Path
import csv
import gc
import os
import shutil

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch


# ============================================================
# 프로젝트 루트 (scripts/ 의 상위 폴더)
# ============================================================
# 스크립트 위치 기준으로 잡아서, CWD가 어디든 경로가 깨지지 않음
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)  # 이후 상대경로도 프로젝트 루트 기준으로 동작


# ============================================================
# 평가할 모델 선택
# ============================================================
# "yolo"   -> YOLO26n 평가
# "yolos"  -> YOLO26s 평가 (진짜 s, runs/05_yolo26s_real_...)
# "yolol"  -> YOLO26l 평가 (runs/03_yolo26l_...)
# "rtdetr" -> RT-DETR-L 평가
# 이 한 줄만 바꿔서 모델별로 돌리면 됨.
MODEL_TYPE = "yolos"


# ============================================================
# Path settings  (모델별로 명시적으로 지정)
# ============================================================

# 학습된 best.pt 경로 (프로젝트 루트 기준)
# ⚠️ 과거 02_train_yolo26l.py fallback 버그로 'yolo26s' 폴더에 실제로는
#    yolo26l 가중치가 저장돼 있었음 → 폴더명을 03_yolo26l_road_mix_vzc로 정정.
#    진짜 s는 02_train_yolo26s.py로 새로 학습 → 05_yolo26s_real_road_mix_vzc.
MODEL_PATHS = {
    "yolo": PROJECT_ROOT / "runs/detect/runs/02_yolo26n_road_mix_vzc/weights/best.pt",
    "yolos": PROJECT_ROOT / "runs/05_yolo26s_real_road_mix_vzc/weights/best.pt",
    "yolol": PROJECT_ROOT / "runs/03_yolo26l_road_mix_vzc/weights/best.pt",
    "rtdetr": PROJECT_ROOT / "runs/detect/runs/03_rtdetr_l_road_mix_vzc/weights/best.pt",
}

# 모델별 출력 서브폴더 이름  (figures/<여기>/ 아래에 저장됨)
EVAL_RUN_NAMES = {
    "yolo": "yolo26n",
    "yolos": "yolo26s",
    "yolol": "yolo26l",
    "rtdetr": "rtdetr_l",
}

# Dataset
DATA_YAML = str(PROJECT_ROOT / "dataset/road_mix_vzc/data.yaml")
TEST_IMAGE_DIR = PROJECT_ROOT / "dataset/road_mix_vzc/images/test"
TEST_LABEL_DIR = PROJECT_ROOT / "dataset/road_mix_vzc/labels/test"

# 평가 figure 저장 루트
# 학습 산출물: runs/detect/runs/...
# 평가 산출물: figures/<model>/...
FIGURES_BASE = PROJECT_ROOT / "figures"


# ============================================================
# Evaluation settings
# ============================================================

IMG_SIZE = 512
DEVICE = 0
EVAL_BATCH = 1

CONF_THRES = 0.25
PRED_IOU_THRES = 0.70
IOU_MATCH_THRES = 0.50

# RT-DETR은 predict 시 GPU 8GB로 부족 → CPU fallback
# YOLO는 GPU 메모리가 부족하지 않으므로 그대로 GPU 사용
PREDICT_DEVICE = "cpu" if MODEL_TYPE == "rtdetr" else DEVICE

NUM_GOOD = 3
NUM_BAD = 3

CLASS_NAMES = [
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


# ============================================================
# Model loader (YOLO / RT-DETR 자동 분기)
# ============================================================

def get_model_path(model_type):
    path = MODEL_PATHS.get(model_type)

    if not path:
        raise ValueError(
            f"Unknown MODEL_TYPE='{model_type}'. "
            f"Use one of: {list(MODEL_PATHS.keys())}"
        )

    p = Path(path).resolve()

    if not p.exists():
        raise FileNotFoundError(
            f"Model not found: {p}\n"
            f"PROJECT_ROOT: {PROJECT_ROOT}\n"
            f"→ MODEL_PATHS['{model_type}']를 실제 best.pt 경로로 수정하세요."
        )

    return str(p)


def load_model(model_path, model_type):
    if model_type == "rtdetr":
        from ultralytics import RTDETR
        print(f"[INFO] Loading RT-DETR from {model_path}")
        return RTDETR(model_path)

    if model_type == "yolo":
        from ultralytics import YOLO
        print(f"[INFO] Loading YOLO from {model_path}")
        return YOLO(model_path)

    if model_type in ("yolos", "yolol"):
        from ultralytics import YOLO
        print(f"[INFO] Loading YOLO from {model_path}")
        return YOLO(model_path)

    raise ValueError(f"Unknown MODEL_TYPE: {model_type}")


# ============================================================
# Label / box utilities
# ============================================================

def yolo_label_path_from_image(image_path: Path) -> Path:
    return TEST_LABEL_DIR / f"{image_path.stem}.txt"


def load_yolo_labels(label_path: Path):
    labels = []

    if not label_path.exists():
        return labels

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls, xc, yc, w, h = parts

            labels.append({
                "cls": int(float(cls)),
                "xywhn": [float(xc), float(yc), float(w), float(h)],
            })

    return labels


def xywhn_to_xyxy_abs(xywhn, img_w, img_h):
    xc, yc, w, h = xywhn

    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def box_iou(box1, box2):
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    area2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))

    union = area1 + area2 - inter

    if union <= 0:
        return 0.0

    return inter / union


def compute_image_score(gt_labels, pred_boxes, pred_classes, img_w, img_h):
    gt_boxes = []

    for gt in gt_labels:
        gt_boxes.append({
            "cls": gt["cls"],
            "box": xywhn_to_xyxy_abs(gt["xywhn"], img_w, img_h),
            "matched": False,
        })

    pred_items = []

    for box, cls in zip(pred_boxes, pred_classes):
        pred_items.append({
            "cls": int(cls),
            "box": np.array(box, dtype=np.float32),
        })

    tp = 0
    fp = 0

    for pred in pred_items:
        best_iou = 0.0
        best_idx = -1

        for i, gt in enumerate(gt_boxes):
            if gt["matched"]:
                continue

            if pred["cls"] != gt["cls"]:
                continue

            iou = box_iou(pred["box"], gt["box"])

            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_idx >= 0 and best_iou >= IOU_MATCH_THRES:
            gt_boxes[best_idx]["matched"] = True
            tp += 1
        else:
            fp += 1

    fn = sum(1 for gt in gt_boxes if not gt["matched"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_items),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def collect_image_paths():
    image_paths = []

    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(TEST_IMAGE_DIR.glob(ext))

    image_paths = sorted(image_paths)

    if not image_paths:
        raise FileNotFoundError(f"No test images found in {TEST_IMAGE_DIR}")

    return image_paths


# ============================================================
# Metric summary CSV
# ============================================================

def save_metric_summary(metrics, eval_dir: Path):
    """
    YOLO vs RT-DETR 비교용 핵심 metric 저장.
    """
    metric_summary_path = eval_dir / "metric_summary.csv"

    metric_summary = {
        "model_type": MODEL_TYPE,
        "split": "test",
        "img_size": IMG_SIZE,
        "precision_mean": float(metrics.box.mp),
        "recall_mean": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "mAP75": float(metrics.box.map75),
    }

    print("\n====================================")
    print("Main Detection Metrics")
    print("====================================")
    print(f"Precision    : {metric_summary['precision_mean']:.4f}")
    print(f"Recall       : {metric_summary['recall_mean']:.4f}")
    print(f"mAP@0.5      : {metric_summary['mAP50']:.4f}")
    print(f"mAP@0.5:0.95 : {metric_summary['mAP50_95']:.4f}")
    print(f"mAP@0.75     : {metric_summary['mAP75']:.4f}")

    with open(metric_summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metric_summary.keys())
        writer.writeheader()
        writer.writerow(metric_summary)

    print(f"[SAVED] Metric summary CSV: {metric_summary_path}")

    return metric_summary_path


# ============================================================
# Custom 9-class confusion matrix
# ============================================================

def get_confusion_matrix_from_metrics(metrics):
    if hasattr(metrics, "confusion_matrix") and metrics.confusion_matrix is not None:
        cm_obj = metrics.confusion_matrix

        if hasattr(cm_obj, "matrix"):
            return np.array(cm_obj.matrix, dtype=np.float64)

    raise RuntimeError(
        "metrics.confusion_matrix.matrix를 찾지 못했습니다. "
        "Ultralytics 버전에 따라 접근 방식이 다를 수 있습니다."
    )


def remove_background_from_cm(cm):
    """
    Ultralytics confusion matrix는 보통 마지막 행/열에 background가 포함됨.
    PPT용으로 9개 학습 클래스만 보여줄 것이므로 background 행/열 제거.
    """
    nc = len(CLASS_NAMES)

    if cm.shape == (nc + 1, nc + 1):
        print("[INFO] Background row/column detected. Removing background.")
        return cm[:nc, :nc]

    if cm.shape == (nc, nc):
        print("[INFO] Confusion matrix already has no background.")
        return cm

    raise RuntimeError(
        f"Unexpected confusion matrix shape: {cm.shape}, "
        f"expected {(nc, nc)} or {(nc + 1, nc + 1)}"
    )


def save_confusion_matrix_9class_with_zeros(cm, save_path: Path, normalize=False):
    """
    9-class confusion matrix 저장.
    - background 제거된 cm 입력
    - 흰색 칸에도 숫자 0을 무조건 표시
    - y축: Predicted
    - x축: True
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = np.array(cm, dtype=np.float64)

    if normalize:
        # x축 True 기준 column normalize
        denom = cm.sum(axis=0, keepdims=True)
        denom[denom == 0] = 1.0
        plot_cm = cm / denom
        title = "Normalized Confusion Matrix"
        make_text = lambda v: f"{v:.2f}"
        is_zero = lambda v: abs(v) < 1e-12
    else:
        plot_cm = cm
        title = "Confusion Matrix"
        make_text = lambda v: str(int(v))
        is_zero = lambda v: int(v) == 0

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(plot_cm, cmap="Blues", interpolation="nearest")

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel("True", fontsize=16)
    ax.set_ylabel("Predicted", fontsize=16)

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))

    ax.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=12)
    ax.set_yticklabels(CLASS_NAMES, fontsize=12)

    max_val = plot_cm.max() if plot_cm.size > 0 else 1.0

    for i in range(plot_cm.shape[0]):
        for j in range(plot_cm.shape[1]):
            value = plot_cm[i, j]
            text = make_text(value)

            if is_zero(value):
                text_color = "black"
                font_weight = "normal"
            else:
                text_color = "white" if value > max_val * 0.45 else "black"
                font_weight = "bold" if value > max_val * 0.45 else "normal"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
                fontweight=font_weight,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)

    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[SAVED] {save_path}")


# ============================================================
# Good / bad detection cases
# ============================================================

def reset_case_dirs(case_dir: Path):
    if case_dir.exists():
        shutil.rmtree(case_dir)

    (case_dir / "good").mkdir(parents=True, exist_ok=True)
    (case_dir / "bad").mkdir(parents=True, exist_ok=True)


def save_case_image(result, dst_path: Path):
    plotted = result.plot()
    cv2.imwrite(str(dst_path), plotted)


def save_case_summary(rows, case_dir: Path):
    csv_path = case_dir / "image_case_scores.csv"

    fieldnames = [
        "image",
        "gt_count",
        "pred_count",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            s = row["score"]

            writer.writerow({
                "image": row["image"],
                "gt_count": s["gt_count"],
                "pred_count": s["pred_count"],
                "tp": s["tp"],
                "fp": s["fp"],
                "fn": s["fn"],
                "precision": f"{s['precision']:.4f}",
                "recall": f"{s['recall']:.4f}",
                "f1": f"{s['f1']:.4f}",
            })

    print(f"[INFO] Case score CSV saved: {csv_path}")


def save_good_bad_detection_cases(model, case_dir: Path):
    """
    2-pass 방식:
      Pass 1: 이미지를 한 장씩 predict → 점수만 저장
      Pass 2: 선별된 good/bad 이미지만 다시 predict → 이미지 저장
    """
    reset_case_dirs(case_dir)

    good_dir = case_dir / "good"
    bad_dir = case_dir / "bad"

    image_paths = collect_image_paths()
    total = len(image_paths)

    print("\n====================================")
    print(f"Pass 1: Scoring {total} test images (one by one)")
    print("====================================")

    rows = []

    for idx, img_path in enumerate(image_paths, start=1):
        results = model.predict(
            source=str(img_path),
            imgsz=IMG_SIZE,
            batch=1,
            device=PREDICT_DEVICE,
            conf=CONF_THRES,
            iou=PRED_IOU_THRES,
            verbose=False,
        )

        result = results[0]
        label_path = yolo_label_path_from_image(img_path)
        gt_labels = load_yolo_labels(label_path)

        img_h, img_w = result.orig_shape

        if result.boxes is None or len(result.boxes) == 0:
            pred_boxes = []
            pred_classes = []
        else:
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_classes = result.boxes.cls.cpu().numpy()

        score = compute_image_score(
            gt_labels=gt_labels,
            pred_boxes=pred_boxes,
            pred_classes=pred_classes,
            img_w=img_w,
            img_h=img_h,
        )

        rows.append({
            "image": img_path.name,
            "path": img_path,
            "score": score,
        })

        del results, result
        gc.collect()

        if idx % 50 == 0 or idx == total:
            print(f"  [{idx}/{total}] scored")

    print(f"[INFO] Scoring done: {len(rows)} images")

    # ─── Good candidates ───
    good_pool = [
        r for r in rows
        if r["score"]["gt_count"] >= 2 and r["score"]["f1"] > 0
    ]

    if len(good_pool) < NUM_GOOD:
        good_pool = [
            r for r in rows
            if r["score"]["f1"] > 0
        ]

    good_rows = sorted(
        good_pool,
        key=lambda r: (
            r["score"]["f1"],
            r["score"]["tp"],
            -r["score"]["fp"],
        ),
        reverse=True,
    )[:NUM_GOOD]

    # ─── Bad candidates ───
    bad_pool = [
        r for r in rows
        if r["score"]["gt_count"] >= 2
    ]

    if len(bad_pool) < NUM_BAD:
        bad_pool = [
            r for r in rows
            if r["score"]["gt_count"] >= 1
        ]

    bad_rows = sorted(
        bad_pool,
        key=lambda r: (
            r["score"]["f1"],
            -r["score"]["fn"],
            -r["score"]["fp"],
        ),
    )[:NUM_BAD]

    save_list = []

    for i, row in enumerate(good_rows, start=1):
        s = row["score"]
        dst = good_dir / (
            f"good_{i}_f1_{s['f1']:.2f}_"
            f"tp{s['tp']}_fp{s['fp']}_fn{s['fn']}_{row['image']}"
        )
        save_list.append((row["path"], dst))

    for i, row in enumerate(bad_rows, start=1):
        s = row["score"]
        dst = bad_dir / (
            f"bad_{i}_f1_{s['f1']:.2f}_"
            f"tp{s['tp']}_fp{s['fp']}_fn{s['fn']}_{row['image']}"
        )
        save_list.append((row["path"], dst))

    if save_list:
        print("\n====================================")
        print(f"Pass 2: Re-predicting {len(save_list)} selected images")
        print("====================================")

        for src_path, dst_path in save_list:
            results = model.predict(
                source=str(src_path),
                imgsz=IMG_SIZE,
                batch=1,
                device=PREDICT_DEVICE,
                conf=CONF_THRES,
                iou=PRED_IOU_THRES,
                verbose=False,
            )

            save_case_image(results[0], dst_path)
            print(f"  [SAVED] {dst_path.name}")

            del results
            gc.collect()

    save_case_summary(rows, case_dir)


# ============================================================
# Main
# ============================================================

def main():
    # ★ 프로세스 우선순위를 낮춰서 다른 작업에 양보
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # Windows
        print("[INFO] Process priority set to BELOW_NORMAL")
    except Exception:
        try:
            os.nice(10)  # Linux/Mac fallback
            print("[INFO] Process niceness set to 10")
        except Exception:
            print("[INFO] Could not lower process priority (non-critical)")

    if MODEL_TYPE not in MODEL_PATHS:
        raise ValueError(
            f"MODEL_TYPE='{MODEL_TYPE}' 잘못됨. "
            f"가능한 값: {list(MODEL_PATHS.keys())}"
        )

    model_path = get_model_path(MODEL_TYPE)
    run_name = EVAL_RUN_NAMES[MODEL_TYPE]

    print("====================================")
    print(f"{MODEL_TYPE.upper()} Evaluation Start")
    print("====================================")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Model       : {model_path}")
    print(f"Data        : {DATA_YAML}")
    print(f"Split       : test")
    print(f"Image size  : {IMG_SIZE}")
    print(f"Batch       : {EVAL_BATCH}")
    print(f"Output base : {FIGURES_BASE}")
    print(f"Run name    : {run_name}")
    print(f"Predict dev : {PREDICT_DEVICE}")
    print("====================================")

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(f"DATA_YAML not found: {DATA_YAML}")

    model = load_model(model_path, MODEL_TYPE)

    # ------------------------------------------------------------
    # 1. Quantitative evaluation
    #    -> figures/<run_name>/ 하위로 저장
    # ------------------------------------------------------------

    metrics = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMG_SIZE,
        batch=EVAL_BATCH,
        device=DEVICE,
        project=str(FIGURES_BASE),
        name=run_name,
        plots=True,
        save_json=False,
        save_txt=False,
        exist_ok=True,
    )

    print("\n====================================")
    print("Evaluation Metrics")
    print("====================================")
    print(metrics)

    # 실제 Ultralytics 저장 폴더 사용
    eval_dir = Path(metrics.save_dir)
    print(f"[INFO] Actual eval directory: {eval_dir}")

    # ------------------------------------------------------------
    # 1-1. Save mAP / Precision / Recall summary
    # ------------------------------------------------------------

    metric_summary_path = save_metric_summary(metrics, eval_dir)

    # ------------------------------------------------------------
    # 2. Custom 9-class confusion matrix (background 제거 + 0 표시)
    # ------------------------------------------------------------

    try:
        cm = get_confusion_matrix_from_metrics(metrics)
        print("[INFO] Original confusion matrix shape:", cm.shape)

        cm_9class = remove_background_from_cm(cm)
        print("[INFO] 9-class confusion matrix shape:", cm_9class.shape)

        save_confusion_matrix_9class_with_zeros(
            cm=cm_9class,
            save_path=eval_dir / "confusion_matrix_9class_with_zeros.png",
            normalize=False,
        )

        save_confusion_matrix_9class_with_zeros(
            cm=cm_9class,
            save_path=eval_dir / "confusion_matrix_9class_normalized_with_zeros.png",
            normalize=True,
        )

    except Exception as e:
        print(f"[WARN] Failed to save custom 9-class confusion matrix: {e}")

    # ------------------------------------------------------------
    # 3. Good / bad detection examples
    # ------------------------------------------------------------

    if MODEL_TYPE == "rtdetr":
        print("\n[INFO] RT-DETR: releasing GPU memory before CPU predict ...")

        del model
        del metrics

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()

        model = load_model(model_path, MODEL_TYPE)

    else:
        print("\n[INFO] YOLO: using the same loaded model for detection cases. No reload needed.")

    case_dir = eval_dir / "detection_cases"
    save_good_bad_detection_cases(model, case_dir)

    print("\n====================================")
    print("Finished")
    print("====================================")
    print(f"All outputs saved under: {eval_dir}")
    print("")
    print("Main metric summary:")
    print(f"  {metric_summary_path}")
    print("")
    print("Curves & confusion matrices:")
    print(f"  {eval_dir / 'BoxF1_curve.png'}")
    print(f"  {eval_dir / 'BoxP_curve.png'}")
    print(f"  {eval_dir / 'BoxPR_curve.png'}")
    print(f"  {eval_dir / 'BoxR_curve.png'}")
    print(f"  {eval_dir / 'confusion_matrix.png'}")
    print(f"  {eval_dir / 'confusion_matrix_normalized.png'}")
    print(f"  {eval_dir / 'confusion_matrix_9class_with_zeros.png'}")
    print(f"  {eval_dir / 'confusion_matrix_9class_normalized_with_zeros.png'}")
    print("")
    print("Detection examples:")
    print(f"  {case_dir / 'good'}")
    print(f"  {case_dir / 'bad'}")
    print("")
    print("Case score CSV:")
    print(f"  {case_dir / 'image_case_scores.csv'}")
    print("====================================")


if __name__ == "__main__":
    main()