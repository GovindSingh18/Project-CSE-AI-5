import os
import logging
from transformers import pipeline
from pathlib import Path

logger = logging.getLogger(__name__)

class ModelLoader:
    """
    Loads either a locally trained model or the pretrained model.
    Priority: Local trained model > Pretrained model
    """
    
    def __init__(self):
        self.model = None
        self.model_source = None
        
    def load_model(self):
        """Load the deepfake detection model"""
        
        # Check for locally trained model first
        local_model_paths = [
            "./deepfake_model_final",
            "./backend/deepfake_model_final",
            "../deepfake_model_final"
        ]
        
        for model_path in local_model_paths:
            if os.path.exists(model_path):
                try:
                    logger.info(f"Loading locally trained model from {model_path}")
                    self.model = pipeline("image-classification", model=model_path)
                    self.model_source = f"local_trained:{model_path}"
                    return self.model
                except Exception as e:
                    logger.warning(f"Failed to load local model from {model_path}: {e}")
        
        # Fallback to pretrained model - try multiple options
        models_to_try = [
            "prithivMLmods/Deep-Fake-Detector-Model",
            "microsoft/resnet-50",
            "google/vit-base-patch16-224"
        ]
        
        for model_name in models_to_try:
            try:
                logger.info(f"Loading pretrained model: {model_name}")
                self.model = pipeline(
                    "image-classification", 
                    model=model_name
                )
                self.model_source = f"pretrained:{model_name}"
                logger.info(f"Successfully loaded model: {model_name}")
                return self.model
            except Exception as e:
                logger.warning(f"Failed to load {model_name}: {e}")
                continue
        
        raise RuntimeError(f"Could not load any deepfake detection model. Tried: {models_to_try}")
    
    def get_model_info(self):
        """Return information about the loaded model"""
        return {
            "model_source": self.model_source,
            "is_trained": "local_trained" in self.model_source if self.model_source else False
        }


# Global model instance
_model_loader = None

def initialize_model():
    """Initialize the global model loader"""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
        _model_loader.load_model()
    return _model_loader

def get_model():
    """Get the loaded model"""
    if _model_loader is None:
        initialize_model()
    return _model_loader.model

def get_model_info():
    """Get information about the loaded model"""
    if _model_loader is None:
        initialize_model()
    return _model_loader.get_model_info()
