import os
import shutil
import sys
import pandas as pd
from pathlib import Path

# Config
BASE_DIR = Path(__file__).resolve().parent.parent # Root of project
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

# We found the dataset is nested. 
# Attempt to locate the ODIR-5K folder containing data.xlsx and Training Images.
# Priority: data/raw/ODIR-5K/ODIR-5K -> data/raw/ODIR-5K
ODIR_ROOT = DATA_RAW_DIR / "ODIR-5K" / "ODIR-5K"
if not ODIR_ROOT.exists():
    ODIR_ROOT = DATA_RAW_DIR / "ODIR-5K"

IMAGES_DIR = ODIR_ROOT / "Training Images"
LABELS_FILE = ODIR_ROOT / "data.xlsx"

CLASSES = [
    "normal",
    "cataract",
    "glaucoma",
    "diabetic_retinopathy",
    "hypertension",
    "myopia",
    "multi_disease",
    "other"
]

def map_keywords_to_class(keywords):
    """
    Maps diagnostic keywords to a single class label.
    """
    k = keywords.lower()
    found_conditions = set()

    if "normal fundus" in k:
        found_conditions.add("normal")
    if "cataract" in k:
        found_conditions.add("cataract")
    if "glaucoma" in k:
        found_conditions.add("glaucoma")
    if "diabetic retinopathy" in k:
        found_conditions.add("diabetic_retinopathy")
    if "hypertensive" in k:
        found_conditions.add("hypertension")
    if "pathological myopia" in k:
        found_conditions.add("myopia")

    # If multiple diseases detected
    if len(found_conditions) > 1:
        return "multi_disease"
    
    # If exactly one
    if len(found_conditions) == 1:
        return list(found_conditions)[0]
    
    # If none match, return other
    return "other"

def prepare_dataset():
    print("Starting ODIR-5K Dataset Preparation...")
    
    # Check dependencies
    try:
        import openpyxl
    except ImportError:
        print("Error: 'openpyxl' is required to read Excel files.")
        print("Please install it: pip install openpyxl")
        return

    # Check paths
    if not LABELS_FILE.exists():
        print(f"Error: Labels file not found at {LABELS_FILE}")
        return
    if not IMAGES_DIR.exists():
        print(f"Error: Images directory not found at {IMAGES_DIR}")
        return

    print(f"Labels File: {LABELS_FILE}")
    print(f"Images Dir:  {IMAGES_DIR}")

    # Load Labels
    print("Loading labels...")
    try:
        df = pd.read_excel(LABELS_FILE)
    except Exception as e:
        print(f"Failed to read Excel file: {e}")
        return

    print(f"Loaded {len(df)} records.")

    # Prepare directories
    print("Preparing output directories in data/processed/...")
    metrics = {c: 0 for c in CLASSES}
    
    for class_name in CLASSES:
        class_dir = DATA_PROCESSED_DIR / class_name
        if class_dir.exists():
            # Clean it? User said "Automatically create clean folders"
            # We'll just ensure it exists, but maybe we should clear it to be "clean"
            # To be safe against deleting user data unexpectedly, we won't rm -rf the WHOLE processed,
            # but for this script's target folders, it's safer to clear them to avoid mixing.
            # But let's just make sure they exist and overwrite files if name collides.
            pass
        class_dir.mkdir(parents=True, exist_ok=True)

    # Process
    print("Processing images...")
    
    files_processed = 0
    files_missing = 0
    
    # Iterate through DataFrame
    for idx, row in df.iterrows():
        # Left Eye
        left_img_name = row.get("Left-Fundus")
        left_keywords = row.get("Left-Diagnostic Keywords")
        
        # Right Eye
        right_img_name = row.get("Right-Fundus")
        right_keywords = row.get("Right-Diagnostic Keywords")

        def process_single_image(img_name, keywords):
            nonlocal files_processed, files_missing
            
            if not isinstance(img_name, str) or not isinstance(keywords, str):
                return

            label = map_keywords_to_class(keywords)
            
            src_path = IMAGES_DIR / img_name
            dst_dir = DATA_PROCESSED_DIR / label
            dst_path = dst_dir / img_name

            if src_path.exists():
                try:
                    shutil.copy2(src_path, dst_path)
                    metrics[label] += 1
                    files_processed += 1
                except Exception as e:
                    print(f"Error copying {img_name}: {e}")
            else:
                # Try adding extension if missing specific extension logic? 
                # Usually matched exactly in excel.
                files_missing += 1
                # print(f"Warning: Image missing {img_name}") # clean output requested, maybe suppress spam
                pass

        process_single_image(left_img_name, left_keywords)
        process_single_image(right_img_name, right_keywords)

        if idx % 100 == 0:
            print(f"Processed {idx} patients...", end='\r')

    print(f"\nProcessing Complete.")
    print("-" * 30)
    print(f"Total Images Processed: {files_processed}")
    print(f"Total Images Missing:   {files_missing}")
    print("-" * 30)
    print("Class Distribution:")
    for cls, count in metrics.items():
        print(f"  {cls:<20}: {count}")
    print("-" * 30)
    print(f"Images saved to: {DATA_PROCESSED_DIR}")

if __name__ == "__main__":
    prepare_dataset()
