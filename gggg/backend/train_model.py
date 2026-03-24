import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification, TrainingArguments, Trainer
from PIL import Image
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dataset path
DATASET_PATH = r"C:\Users\bhara\.cache\kagglehub\datasets\hungle3401\faceforensics\versions\1\FF++"

class FaceForensicsDataset(Dataset):
    """
    Custom Dataset for FaceForensics++ dataset.
    Expects folder structure:
    - FF++/
      - real/
      - fake/
    """
    
    def __init__(self, image_paths, labels, processor, max_frames=5):
        """
        Args:
            image_paths: List of paths to images/videos
            labels: List of labels (0=real, 1=fake)
            processor: Image processor from transformers
            max_frames: Max frames to extract from video
        """
        self.image_paths = image_paths
        self.labels = labels
        self.processor = processor
        self.max_frames = max_frames
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Extract frames from video or load image
        if path.endswith(('.mp4', '.avi', '.mov')):
            frames = self._extract_frames_from_video(path)
        else:
            frames = [Image.open(path).convert('RGB')]
        
        # Process frames with the image processor
        if frames:
            # Use first frame or average of frames
            frame = frames[0]
            inputs = self.processor(frame, return_tensors='pt')
            
            return {
                'pixel_values': inputs['pixel_values'].squeeze(),
                'labels': torch.tensor(label, dtype=torch.long)
            }
    
    def _extract_frames_from_video(self, video_path, num_frames=5):
        """Extract frames from video file"""
        frames = []
        try:
            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if frame_count == 0:
                return frames
            
            # Sample frames evenly throughout video
            frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
            
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame_rgb))
            
            cap.release()
        except Exception as e:
            logger.warning(f"Error extracting frames from {video_path}: {e}")
        
        return frames


def prepare_dataset():
    """Prepare dataset by collecting all image/video paths and labels"""
    logger.info("Preparing dataset...")
    
    image_paths = []
    labels = []
    
    # Real samples (label=0)
    real_dir = os.path.join(DATASET_PATH, 'real')
    if os.path.exists(real_dir):
        for filename in os.listdir(real_dir):
            filepath = os.path.join(real_dir, filename)
            if os.path.isfile(filepath) and filename.endswith(('.mp4', '.avi', '.mov', '.jpg', '.png')):
                image_paths.append(filepath)
                labels.append(0)
    
    # Fake samples (label=1)
    fake_dir = os.path.join(DATASET_PATH, 'fake')
    if os.path.exists(fake_dir):
        for filename in os.listdir(fake_dir):
            filepath = os.path.join(fake_dir, filename)
            if os.path.isfile(filepath) and filename.endswith(('.mp4', '.avi', '.mov', '.jpg', '.png')):
                image_paths.append(filepath)
                labels.append(1)
    
    logger.info(f"Total samples found: {len(image_paths)}")
    logger.info(f"Real samples: {sum(1 for l in labels if l == 0)}")
    logger.info(f"Fake samples: {sum(1 for l in labels if l == 1)}")
    
    return image_paths, labels


def main():
    """Main training function"""
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        logger.error(f"Dataset not found at {DATASET_PATH}")
        return
    
    logger.info("=" * 50)
    logger.info("FaceForensics++ Deepfake Detection Training")
    logger.info("=" * 50)
    
    # Prepare dataset
    image_paths, labels = prepare_dataset()
    
    if len(image_paths) == 0:
        logger.error("No samples found in dataset!")
        return
    
    # Split dataset
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    logger.info(f"Training samples: {len(train_paths)}")
    logger.info(f"Validation samples: {len(val_paths)}")
    
    # Load pre-trained model and processor
    logger.info("Loading pre-trained model...")
    model_name = "prithivMLmods/Deep-Fake-Detector-Model"
    
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        logger.info("Attempting to load alternative model...")
        # Fallback to a standard vision model
        model_name = "google/vit-base-patch16-224-in21k"
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(
            model_name,
            num_labels=2,
            id2label={0: "real", 1: "fake"},
            label2id={"real": 0, "fake": 1}
        )
    
    # Create datasets
    train_dataset = FaceForensicsDataset(train_paths, train_labels, processor)
    val_dataset = FaceForensicsDataset(val_paths, val_labels, processor)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./deepfake_model",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        learning_rate=2e-5,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    # Train model
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    logger.info("Saving trained model...")
    trainer.save_model("./deepfake_model_final")
    processor.save_pretrained("./deepfake_model_final")
    
    logger.info("=" * 50)
    logger.info("Training completed successfully!")
    logger.info("Model saved to: ./deepfake_model_final")
    logger.info("=" * 50)
    
    # Evaluate on validation set
    logger.info("Evaluating model...")
    eval_results = trainer.evaluate()
    logger.info(f"Validation Results: {eval_results}")


if __name__ == "__main__":
    main()
