import os
import glob
import logging
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from configs.config import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "preprocessing.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def preprocess_images():
    """
    Reads images from RAW_DATA_DIR, resizes, and saves to PROCESSED_DATA_DIR.
    """
    input_dir = config.RAW_DATA_DIR
    output_dir = config.PROCESSED_DATA_DIR
    img_size = config.IMG_SIZE
    
    logger.info(f"Starting preprocessing from {input_dir} to {output_dir}")
    
    if not input_dir.exists():
        logger.error(f"Input directory {input_dir} does not exist. Run download_dataset.py first.")
        return

    # Define transforms (Resize only for saving to disk)
    resize_transform = transforms.Resize((img_size, img_size))

    # Find all images
    # We look for png, jpg, jpeg
    patterns = ["**/*.png", "**/*.jpg", "**/*.jpeg"]
    image_paths = []
    for p in patterns:
        image_paths.extend(glob.glob(os.path.join(input_dir, p), recursive=True))

    logger.info(f"Found {len(image_paths)} images.")
    
    if len(image_paths) == 0:
        logger.warning("No images found. Check your data directory.")
        return

    success_count = 0
    error_count = 0

    for img_path in tqdm(image_paths):
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                
                # Apply resize
                img_processed = resize_transform(img)
                
                # Construct output path
                # We want to preserve specific subfolders like 'train', 'test', or class names
                # relative_path = img_path relative to input_dir
                rel_path = os.path.relpath(img_path, input_dir)
                save_path = output_dir / rel_path
                
                # Ensure directory exists
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Save
                img_processed.save(save_path)
                success_count += 1
                
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            error_count += 1

    logger.info(f"Preprocessing complete. Success: {success_count}, Errors: {error_count}")

if __name__ == "__main__":
    preprocess_images()