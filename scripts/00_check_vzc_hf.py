import json
from pathlib import Path
from collections import Counter

from huggingface_hub import hf_hub_download, list_repo_files


REPO_ID = "vzc-research-chapter/vzc-traffic-light-dataset"
OUT_DIR = Path("dataset/raw_vzc")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def download_file(filename):
    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=filename,
        local_dir=str(OUT_DIR),
    )
    return Path(path)


def inspect_coco_json(json_path):
    print("\n" + "=" * 70)
    print(f"[Inspect JSON] {json_path}")
    print("=" * 70)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("\n[Top-level keys]")
    print(list(data.keys()))

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    print("\n[Counts]")
    print("images     :", len(images))
    print("annotations:", len(annotations))
    print("categories :", len(categories))

    print("\n[Categories]")
    for c in categories:
        print(c)

    print("\n[First image sample]")
    if images:
        print(json.dumps(images[0], indent=2, ensure_ascii=False)[:2000])

    print("\n[First annotation sample]")
    if annotations:
        print(json.dumps(annotations[0], indent=2, ensure_ascii=False)[:2000])

    cat_counter = Counter()
    for ann in annotations:
        cat_counter[ann.get("category_id")] += 1

    print("\n[Annotation count by category_id]")
    for k, v in sorted(cat_counter.items()):
        print(f"{k}: {v}")

    return data


def main():
    print("[1] Listing repo files...")
    files = list_repo_files(REPO_ID, repo_type="dataset")

    print(f"\nTotal repo files: {len(files)}")

    image_files = [
        f for f in files
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    json_files = [
        f for f in files
        if f.lower().endswith(".json")
    ]

    print("\n[Image files count]")
    print(len(image_files))

    print("\n[JSON files found]")
    if json_files:
        for f in json_files:
            print(f)
    else:
        print("No .json files found by list_repo_files().")

    print("\n[First 30 image files]")
    for f in image_files[:30]:
        print(f)

    if not json_files:
        print("\n[ERROR] JSON 파일을 repo file list에서 찾지 못함.")
        print("HF repo 구조가 예상과 다름. 이 경우 dataset card의 data_files 구조를 확인해야 함.")
        return

    print("\n[2] Downloading JSON files...")
    downloaded_jsons = []

    for jf in json_files:
        try:
            p = download_file(jf)
            downloaded_jsons.append(p)
            print(f"Downloaded: {jf} -> {p}")
        except Exception as e:
            print(f"[SKIP] failed to download {jf}: {e}")

    print("\n[3] Inspecting downloaded JSON files...")
    for p in downloaded_jsons:
        try:
            inspect_coco_json(p)
        except Exception as e:
            print(f"[SKIP] failed to inspect {p}: {e}")

    print("\nDone.")
    print("다음 단계: image file_name과 repo image path가 어떻게 매칭되는지 확인 후 YOLO 변환 코드 작성.")


if __name__ == "__main__":
    main()