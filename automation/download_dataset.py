import os
import zipfile
import logging
from kaggle.api.kaggle_api_extended import KaggleApi
from configs.config import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "dataset_download.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def download_dataset():
    """
    Downloads the dataset from Kaggle.
    """
    logger.info("Starting dataset download process...")
    
    if (config.RAW_DATA_DIR / "train_images").exists() or (config.RAW_DATA_DIR / "train").exists():
        logger.info("Dataset directories found. Assuming dataset is already downloaded.")
        return

    logger.info("Authenticating with Kaggle...")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        logger.error(f"Kaggle authentication failed: {e}")
        logger.error("Ensure 'kaggle.json' is in ~/.kaggle/ or env vars are set.")
        return

    logger.info(f"Downloading dataset: {config.DATASET_NAME}...")
    try:
        # We will attempt to download the competition files
        # Note: This might be large.
        api.competition_download_files(config.DATASET_NAME, path=config.RAW_DATA_DIR, quiet=False)
        logger.info("Download completed.")
        
        # Unzip
        zip_path = config.RAW_DATA_DIR / f"{config.DATASET_NAME}.zip"
        if zip_path.exists():
            logger.info(f"Extracting {zip_path}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(config.RAW_DATA_DIR)
            logger.info("Extraction complete.")
            # os.remove(zip_path) # Optional cleanup
        else:
            logger.warning("Zip file not found, maybe files were downloaded strictly?")
            
    except Exception as e:
        logger.error(f"Download or extraction failed: {e}")
        logger.info("Please manually download the dataset to data/raw/")

if __name__ == "__main__":
    download_dataset()