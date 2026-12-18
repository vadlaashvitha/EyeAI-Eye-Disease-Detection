# EyeAI Professional

A production-quality AI system for Eye Disease Detection and Severity Classification using medical images.

## Features
- **Multi-class Classification**: (No DR, Mild, Moderate, Severe, Proliferative)
- **Transfer Learning**: EfficientNetB0 backbone.
- **Explainable AI**: Grad-CAM visualization.
- **API**: FastAPI backend with robust error handling.
- **Pipeline**: Automated dataset download, preprocessing, and training.
- **Production Ready**: Centralized config, logging, and reproducibility.

## Project Structure
```
EyeAI_Professional/
├── api/                # FastAPI server
├── configs/            # Configuration (config.py)
├── data/               # Data storage (raw, processed)
├── inference/          # Inference logic
├── logs/               # Application logs
├── models/             # Saved models
├── preprocessing/      # Image processing scripts
├── scripts/            # Utility scripts (download)
├── training/           # Training loop
└── requirements.txt    # Dependencies
```

## Configuration
All settings (paths, hyperparameters, model constants) are managed in `configs/config.py`.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Kaggle Setup**
   - Place `kaggle.json` in `~/.kaggle/` or `C:\Users\<User>\.kaggle\`.

## Usage pipeline

### 1. Download Dataset
The script checks availability and downloads via Kaggle API. Logs to `logs/dataset_download.log`.
```bash
python scripts/download_dataset.py
```

### 2. Preprocess Images
Resizes to 224x224 and organizes data. Logs to `logs/preprocessing.log`.
```bash
python preprocessing/preprocess.py
```

### 3. Train Model
Trains EfficientNetB0 with reproducible seeds. Logs to `logs/training.log`.
```bash
python training/train.py
```

### 4. Run API Server
Start the server. Logs to console/uvicorn.
```bash
python api/main.py
```

## API Endpoints
- **POST /predict**: Upload image -> JSON response with class & confidence.
- **POST /explain**: Upload image -> Returns Grad-CAM heatmap image.

## Logging
Check the `logs/` directory for detailed execution logs of each component.
