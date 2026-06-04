from pathlib import Path
import cv2
from datasets import load_dataset
from ultralytics import YOLO


# ============================================================
# 경로 설정
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "runs/detect/runs/02_yolo26n_road_mix_vzc/weights/best.pt"

OUT_ROOT = PROJECT_ROOT / "runs/nuscenes_hf_check"
IMG_DIR = OUT_ROOT / "images"
INPUT_VIDEO = OUT_ROOT / "nuscenes_cam_front_input.mp4"

IMG_DIR.mkdir(parents=True, exist_ok=True)

# 몇 프레임 볼지
N_IMAGES = 300

# 영상 FPS
FPS = 10


def download_hf_images():
    print("====================================")
    print("Download nuScenes CAM_FRONT images from Hugging Face")
    print("====================================")

    ds = load_dataset(
        "Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT",
        split="train",
        streaming=True,
    )

    saved_paths = []

    for i, sample in enumerate(ds):
        if i >= N_IMAGES:
            break

        img = sample["image"]
        save_path = IMG_DIR / f"nuscenes_front_{i:05d}.jpg"
        img.save(save_path)
        saved_paths.append(save_path)

    print(f"Saved images: {len(saved_paths)}")
    return saved_paths


def make_video(image_paths):
    print("====================================")
    print("Make input video")
    print("====================================")

    if len(image_paths) == 0:
        raise RuntimeError("No images found.")

    first = cv2.imread(str(image_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read image: {image_paths[0]}")

    h, w = first.shape[:2]

    writer = cv2.VideoWriter(
        str(INPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (w, h),
    )

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"Skip unreadable image: {p}")
            continue

        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))

        writer.write(img)

    writer.release()

    print(f"Input video saved: {INPUT_VIDEO}")
    return INPUT_VIDEO


def run_yolo_predict(video_path):
    print("====================================")
    print("Run YOLO prediction")
    print("====================================")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    model.predict(
        source=str(video_path),
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        project=str(OUT_ROOT),
        name="yolo26l_bbox_video",
        exist_ok=True,
    )

    print("====================================")
    print("Prediction finished")
    print("Check result folder:")
    print(OUT_ROOT / "yolo26l_bbox_video")
    print("====================================")


def main():
    # image_paths = download_hf_images()
    # video_path = make_video(image_paths)

    video_path = OUT_ROOT / "nuscenes_cam_front_input.mp4"
    run_yolo_predict(video_path)


if __name__ == "__main__":
    main()