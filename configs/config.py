import os
from pathlib import Path

class Config:
    # Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "datasets"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    SPLITS_DIR = DATA_DIR / "splits"
    
    # Renamed directories
    MODELS_DIR = BASE_DIR / "model_store"
    LOGS_DIR = BASE_DIR / "system_logs"
    INFERENCE_DIR = BASE_DIR / "inference_engine" # Keeping for logic support
    TRAINING_DIR = BASE_DIR / "model_training"
    PREPROCESSING_DIR = BASE_DIR / "data_pipeline"
    AUTOMATION_DIR = BASE_DIR / "automation"
    WEB_DIR = BASE_DIR / "web_app"
    REPORTS_DIR = BASE_DIR / "reports"
    ASSETS_DIR = BASE_DIR / "assets"
    
    # Create directories if they don't exist
    for path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR, ASSETS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    # Data
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Model
    MODEL_NAME = "efficientnet_b0"
    NUM_CLASSES = 8
    
    @property
    def CLASSES(self):
        import json
        with open(self.BASE_DIR / "configs" / "class_map.json", 'r') as f:
            mapping = json.load(f)
            # Sort by keys to ensure alphabetical/index consistency
            return [mapping[str(i)] for i in range(len(mapping))]
    
    MODEL_SAVE_PATH = MODELS_DIR / "efficientnet_b0_eye_disease.pth"
    
    # Training
    EPOCHS = 10
    LEARNING_RATE = 1e-4
    SEED = 42
    
    # Dataset specific
    # Using 'aptos2019-blindness-detection'
    DATASET_NAME = "aptos2019-blindness-detection"

config = Config()
