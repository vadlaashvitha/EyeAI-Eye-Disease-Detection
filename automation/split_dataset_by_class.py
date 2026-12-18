import os
import random
import shutil
import sys
from pathlib import Path

def split_dataset_by_class():
    """
    Splits images from data/processed/<class> into 
    data/processed_split/{train,val,test}/<class>
    """
    # Setup Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    SOURCE_DIR = BASE_DIR / "data" / "processed"
    DEST_DIR = BASE_DIR / "data" / "processed_split"
    
    # Ratios
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.20
    # TEST_RATIO = 0.10 (implicit remainder)

    # Classes to ignore (directories found in processed that are not classes)
    IGNORE_DIRS = {
        'ODIR-5K', 'train', 'val', 'test', 'processed_split', 'logs', 'models'
    }

    # Discover classes
    if not SOURCE_DIR.exists():
        print(f"Error: Source directory {SOURCE_DIR} does not exist.")
        return

    # Get all subdirectories that are not in ignore list
    classes = [
        d.name for d in SOURCE_DIR.iterdir() 
        if d.is_dir() and d.name not in IGNORE_DIRS and not d.name.startswith('.')
    ]
    
    if not classes:
        print("No class directories found in source.")
        return

    print(f"Found classes: {classes}")
    print(f"Splitting into {DEST_DIR} ...")

    random.seed(42) # Ensure reproducibility

    summary = {}

    for class_name in classes:
        class_src_dir = SOURCE_DIR / class_name
        
        # Prepare destinations
        train_dst = DEST_DIR / "train" / class_name
        val_dst = DEST_DIR / "val" / class_name
        test_dst = DEST_DIR / "test" / class_name
        
        for d in [train_dst, val_dst, test_dst]:
            d.mkdir(parents=True, exist_ok=True)
            
        # Gather images
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [
            f for f in class_src_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in valid_extensions
        ]
        
        # Shuffle
        random.shuffle(images)
        total = len(images)
        
        # Split indices
        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)
        
        train_imgs = images[:train_end]
        val_imgs = images[train_end:val_end]
        test_imgs = images[val_end:]
        
        # Copy function
        def copy_files(file_list, target_dir):
            count = 0
            for src_file in file_list:
                try:
                    shutil.copy2(src_file, target_dir / src_file.name)
                    count += 1
                except Exception as e:
                    print(f" [Warning] Failed to copy {src_file.name}: {e}")
            return count

        print(f"Processing '{class_name}': {total} images found.")
        
        c_train = copy_files(train_imgs, train_dst)
        c_val = copy_files(val_imgs, val_dst)
        c_test = copy_files(test_imgs, test_dst)
        
        summary[class_name] = {'train': c_train, 'val': c_val, 'test': c_test}

    # Print Summary
    print("\n" + "="*50)
    print(f"{'Class':<20} | {'Train':<8} | {'Val':<8} | {'Test':<8}")
    print("-" * 50)
    
    total_train = 0
    total_val = 0
    total_test = 0
    
    for cls in sorted(summary.keys()):
        stats = summary[cls]
        print(f"{cls:<20} | {stats['train']:<8} | {stats['val']:<8} | {stats['test']:<8}")
        total_train += stats['train']
        total_val += stats['val']
        total_test += stats['test']
        
    print("-" * 50)
    print(f"{'TOTAL':<20} | {total_train:<8} | {total_val:<8} | {total_test:<8}")
    print("="*50)
    print(f"\nDataset split complete -> {DEST_DIR}")

if __name__ == "__main__":
    split_dataset_by_class()
