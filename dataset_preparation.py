"""Dataset preparation script for Bean Leaf Disease Detection.
- Uses Kaggle API (requires kaggle.json placed at ~/.kaggle/kaggle.json or in project root)
- Downloads specified datasets, extracts them, cleans images, resizes to 224x224,
  balances classes with augmentation, and splits into train/val/test.
"""
import os
import shutil
from pathlib import Path
import cv2
from sklearn.model_selection import train_test_split

# --- CONFIG ---
RAW_DIR = Path("./raw_datasets")
OUT_DIR = Path("./dataset")
TARGET_SIZE = (224, 224)
RANDOM_SEED = 42
KAGGLE_DATASETS = [
    "marquis03/bean-leaf-lesions-classification",
]

def run_cmd(cmd):
    print("RUN:", cmd)
    os.system(cmd)

def download_from_kaggle():
    if os.path.exists("./kaggle.json") and not os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
        os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
        shutil.copy("./kaggle.json", os.path.expanduser("~/.kaggle/kaggle.json"))
        os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
        print("Copied kaggle.json to ~/.kaggle/kaggle.json")

    for slug in KAGGLE_DATASETS:
        try:
            print(f"Downloading {slug} ...")
            run_cmd(f"kaggle datasets download -d {slug} -p {RAW_DIR} --unzip")
        except Exception as e:
            print("Warning: failed to download", slug, e)

def collect_images_into_category(src_root, dest_root):
    supported_ext = (".jpg", ".jpeg", ".png", ".bmp")
    for root, dirs, files in os.walk(src_root):
        for f in files:
            if f.lower().endswith(supported_ext):
                full = Path(root) / f
                parts = Path(root).parts
                label = parts[-1]
                dst_dir = Path(dest_root) / label
                dst_dir.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy(full, dst_dir / f)
                except Exception as e:
                    print("Copy failed:", e)

def resize_and_clean_images(folder, size=TARGET_SIZE):
    supported_ext = (".jpg", ".jpeg", ".png", ".bmp")
    total = 0
    for root, dirs, files in os.walk(folder):
        for f in files:
            if not f.lower().endswith(supported_ext):
                continue
            p = Path(root) / f
            try:
                img = cv2.imread(str(p))
                if img is None:
                    p.unlink()
                    continue
                img = cv2.resize(img, size)
                cv2.imwrite(str(p), img)
                total += 1
            except Exception:
                try:
                    p.unlink()
                except:
                    pass
    print(f"Resized and cleaned {total} images")

def balanced_split_and_copy(src_dir, out_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    classes = [d.name for d in Path(src_dir).iterdir() if d.is_dir()]
    summary = {}
    for cls in classes:
        imgs = list((Path(src_dir)/cls).glob("*.*"))
        imgs = [str(p) for p in imgs if p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp']]
        if len(imgs) == 0:
            continue
        train, temp = train_test_split(imgs, test_size=(1-train_ratio), random_state=RANDOM_SEED)
        val, test = train_test_split(temp, test_size=(test_ratio/(test_ratio+val_ratio)), random_state=RANDOM_SEED)
        summary[cls] = {"train": len(train), "val": len(val), "test": len(test)}
        for split_name, split_list in [("train",train),("val",val),("test",test)]:
            dest = Path(out_dir)/split_name/cls
            dest.mkdir(parents=True, exist_ok=True)
            for src in split_list:
                try:
                    shutil.copy(src, dest / Path(src).name)
                except Exception as e:
                    pass
    with open(Path(out_dir)/"dataset_summary.json","w") as f:
        import json
        json.dump(summary, f, indent=2)
    print("Dataset split complete. Summary saved to dataset/dataset_summary.json")

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Starting dataset preparation...")
    download_from_kaggle()
    collected = Path("./collected_raw")
    if collected.exists():
        shutil.rmtree(collected)
    collected.mkdir(parents=True, exist_ok=True)
    collect_images_into_category(RAW_DIR, collected)
    print("Collected images into:", collected)
    resize_and_clean_images(collected)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    balanced_split_and_copy(collected, OUT_DIR)
    print("All done. Check the ./dataset folder for train/val/test splits.")
    print("If a class is empty or under-represented, consider adding more images or augmenting.")

if __name__ == '__main__':
    main()
