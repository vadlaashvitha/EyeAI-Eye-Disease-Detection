import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import copy
import time
import logging
import random
import numpy as np
from configs.config import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    """Sets seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed}")

def train_model():
    set_seed(config.SEED)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resume((config.IMG_SIZE, config.IMG_SIZE)) if not os.path.exists(config.PROCESSED_DATA_DIR) else transforms.Compose([]), # Handle if using raw vs processed
            # Assuming we are running on 'processed' data which is already resized? 
            # Actually, standard practice is to augment on the fly.
            # If using processed data, it is already 224x224. 
            # But let's be safe and ensure size.
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)), 
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Data Loading
    # We prefer processed directory, but failover to raw if empty?
    # Let's enforce PROCESSED_DATA_DIR as per pipeline
    data_source = config.DATA_DIR / "processed_split"
    logger.info(f"Loading data from {data_source}")

    image_datasets = {}
    dataloaders = {}
    dataset_sizes = {}
    
    for phase in ['train', 'val']:
        target_dir = data_source / phase
        if not target_dir.exists():
            logger.error(f"Directory {target_dir} not found. Cannot proceed.")
            # If val is missing, maybe split? avoiding complexity for now.
            if phase == 'train':
                return
            continue # skip val
            
        try:
            image_datasets[phase] = datasets.ImageFolder(target_dir, data_transforms[phase])
            dataloaders[phase] = DataLoader(
                image_datasets[phase], 
                batch_size=config.BATCH_SIZE, 
                shuffle=True, 
                num_workers=config.NUM_WORKERS
            )
            dataset_sizes[phase] = len(image_datasets[phase])
            logger.info(f"{phase} dataset size: {dataset_sizes[phase]}")
        except Exception as e:
            logger.error(f"Error loading {phase} dataset: {e}")
            return

    # Model Setup
    try:
        logger.info(f"Initializing {config.MODEL_NAME}...")
        model = models.efficientnet_b0(pretrained=True)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 8)
        model = model.to(device)
    except Exception as e:
        logger.error(f"Error initializing model: {e}")
        return

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Loop
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    logger.info("Starting training loop...")
    for epoch in range(config.EPOCHS):
        logger.info(f'Epoch {epoch+1}/{config.EPOCHS}')
        
        for phase in ['train', 'val']:
            if phase not in dataloaders: continue
            
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            logger.info(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    time_elapsed = time.time() - since
    logger.info(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    logger.info(f'Best val Acc: {best_acc:4f}')

    # Save
    model.load_state_dict(best_model_wts)
    if not config.MODELS_DIR.exists():
        config.MODELS_DIR.mkdir(parents=True)
        
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    logger.info(f"Model saved to {config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()